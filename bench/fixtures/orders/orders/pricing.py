"""Order pricing: line totals, discounts, coupons, tax and the final quote.

Order of operations (finance signed this off; tests pin it):

1. line subtotal  = unit price x quantity
2. bulk discount  = BULK_DISCOUNT_PERCENT off a line when its quantity is at least
                    BULK_THRESHOLD units
3. coupon         = applied to the discounted subtotal of eligible lines, never below zero
4. tax            = per line, on the amount after discounts and the line's share of the coupon,
                    at the rate for its tax class and the order's region
5. rounding       = each line's net and tax are rounded to cents; the quote total is the
                    sum of rounded parts, so lines always add up to the total
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

from orders.catalog import Catalog, Product
from orders.money import ZERO, allocate, percent_of, round_money, sum_money, to_decimal

BULK_THRESHOLD = 10
BULK_DISCOUNT_PERCENT = Decimal("5")

TAX_RATES: dict[str, dict[str, Decimal]] = {
    "US-CA": {"standard": Decimal("7.25"), "reduced": Decimal("0"), "exempt": Decimal("0")},
    "US-NY": {"standard": Decimal("4"), "reduced": Decimal("0"), "exempt": Decimal("0")},
    "DE": {"standard": Decimal("19"), "reduced": Decimal("7"), "exempt": Decimal("0")},
    "FR": {"standard": Decimal("20"), "reduced": Decimal("5.5"), "exempt": Decimal("0")},
}


class PricingError(ValueError):
    """Invalid order or unsupported region."""


@dataclass(frozen=True)
class OrderLine:
    sku: str
    quantity: int


@dataclass(frozen=True)
class Coupon:
    code: str
    percent: Decimal | None = None
    amount: Decimal | None = None
    only_tags: frozenset[str] = field(default_factory=frozenset)

    def applies_to(self, product: Product) -> bool:
        return not self.only_tags or bool(self.only_tags & product.tags)


@dataclass(frozen=True)
class Order:
    lines: tuple[OrderLine, ...]
    region: str
    placed_on: date
    coupon: Coupon | None = None


@dataclass
class QuotedLine:
    sku: str
    quantity: int
    unit_price: Decimal
    subtotal: Decimal
    bulk_discount: Decimal
    coupon_share: Decimal
    net: Decimal
    tax: Decimal

    @property
    def total(self) -> Decimal:
        return self.net + self.tax


@dataclass
class Quote:
    lines: list[QuotedLine]
    region: str

    @property
    def net(self) -> Decimal:
        return sum_money(line.net for line in self.lines)

    @property
    def tax(self) -> Decimal:
        return sum_money(line.tax for line in self.lines)

    @property
    def total(self) -> Decimal:
        return self.net + self.tax


def bulk_discount(subtotal: Decimal, quantity: int) -> Decimal:
    """Discount for a line of `quantity` units (unrounded)."""
    if quantity > BULK_THRESHOLD:
        return percent_of(subtotal, BULK_DISCOUNT_PERCENT)
    return ZERO


def tax_rate(region: str, tax_class: str) -> Decimal:
    try:
        return TAX_RATES[region][tax_class]
    except KeyError:
        raise PricingError(f"no tax rate for region {region!r}, class {tax_class!r}") from None


def _coupon_total(coupon: Coupon, eligible_base: Decimal) -> Decimal:
    if coupon.percent is not None:
        value = percent_of(eligible_base, coupon.percent)
    elif coupon.amount is not None:
        value = to_decimal(coupon.amount)
    else:
        raise PricingError(f"coupon {coupon.code} has neither percent nor amount")
    return min(value, eligible_base)


def quote(order: Order, catalog: Catalog) -> Quote:
    if order.region not in TAX_RATES:
        raise PricingError(f"unsupported region {order.region!r}")
    if not order.lines:
        raise PricingError("order has no lines")

    products: list[Product] = []
    for line in order.lines:
        if line.quantity <= 0:
            raise PricingError(f"{line.sku}: quantity must be positive")
        product = catalog.get(line.sku)
        if not product.is_available(order.placed_on):
            raise PricingError(f"{line.sku} is not available on {order.placed_on}")
        products.append(product)

    subtotals = [p.unit_price * line.quantity for p, line in zip(products, order.lines)]
    discounts = [bulk_discount(s, line.quantity) for s, line in zip(subtotals, order.lines)]
    discounted = [s - d for s, d in zip(subtotals, discounts)]

    shares = [ZERO] * len(products)
    if order.coupon is not None:
        eligible = [i for i, p in enumerate(products) if order.coupon.applies_to(p)]
        base = sum_money(discounted[i] for i in eligible)
        if base > 0:
            coupon_value = _coupon_total(order.coupon, base)
            split = allocate(coupon_value, [discounted[i] for i in eligible])
            for i, part in zip(eligible, split):
                shares[i] = part

    quoted: list[QuotedLine] = []
    for p, line, sub, disc, after, share in zip(products, order.lines, subtotals, discounts, discounted, shares):
        net = round_money(after - share)
        tax = round_money(percent_of(net, tax_rate(order.region, p.tax_class)))
        quoted.append(
            QuotedLine(
                sku=p.sku,
                quantity=line.quantity,
                unit_price=p.unit_price,
                subtotal=sub,
                bulk_discount=disc,
                coupon_share=share,
                net=net,
                tax=tax,
            )
        )
    return Quote(lines=quoted, region=order.region)
