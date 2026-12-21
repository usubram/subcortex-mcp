"""Buy 4 get 1 free: OUT-3792

Rule (signed off by finance, ticket FIN-4669):
    Buy 4 OUT-3792, get 1 free: in every complete group of 5 units of OUT-3792, 1 of them are
    free. Partial groups get nothing.

Owner: pricing-team. Active 2026-01-12 to 2026-12-30 inclusive; outside that window the rule never
applies. The discount is rounded to cents, half up, once per rule.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal

from promos.base import Rule, RuleError
from promos.cart import Cart
from promos.money import ZERO, cents, percent

CODE = "P07-OUTDOO"
ACTIVE_FROM = date(2026, 1, 12)
ACTIVE_UNTIL = date(2026, 12, 30)


@dataclass(frozen=True)
class Params:
    sku: str
    buy: int
    free: int

    def validate(self) -> None:
        if self.buy < 1 or self.free < 1:
            raise RuleError(f"{CODE}: buy and free must be positive")


PARAMS = Params(sku="OUT-3792", buy=4, free=1)

def _unit_price(cart: Cart, sku: str) -> Decimal:
    """Price of one unit of `sku` in this cart (all units of a SKU share one price)."""
    return cart.unit_price_of(sku)


class OutdoorBuy4Get1Rule(Rule):
    code = CODE
    title = "Buy 4 get 1 free: OUT-3792"

    def __init__(self, params: Params = PARAMS) -> None:
        params.validate()
        self.params = params

    def active_on(self, day: date) -> bool:
        return ACTIVE_FROM <= day <= ACTIVE_UNTIL

    def applies(self, cart: Cart) -> bool:
        if not self.active_on(cart.placed_on):
            return False
        return cart.quantity_of(self.params.sku) >= self.params.buy + self.params.free

    def discount(self, cart: Cart) -> Decimal:
        if not self.applies(cart):
            return ZERO
        qty = cart.quantity_of(self.params.sku)
        groups = qty // (self.params.buy + self.params.free)
        return cents(groups * self.params.free * _unit_price(cart, self.params.sku))

    def explain(self, cart: Cart) -> list[str]:
        lines = [f"{CODE}: {self.title}"]
        if not self.active_on(cart.placed_on):
            lines.append(f"  inactive on {cart.placed_on.isoformat()} (window {ACTIVE_FROM}..{ACTIVE_UNTIL})")
            return lines
        if not self.applies(cart):
            lines.append("  conditions not met")
            return lines
        lines.append(f"  discount {self.discount(cart)}")
        return lines

    def audit_record(self, cart: Cart) -> dict[str, object]:
        return {
            "code": CODE,
            "customer": cart.customer_id,
            "day": cart.placed_on.isoformat(),
            "region": cart.region,
            "applied": self.applies(cart),
            "discount": str(self.discount(cart)),
            "params": {k: str(v) for k, v in asdict(self.params).items()},
        }


RULE = OutdoorBuy4Get1Rule()
