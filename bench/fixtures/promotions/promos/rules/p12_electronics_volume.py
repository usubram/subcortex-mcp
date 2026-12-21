"""Volume pricing ELE-8030

Rule (signed off by finance, ticket FIN-4004):
    ELE-8030 volume pricing: 4% off the ELE-8030 line at 6 to 11 units, 8% at 12 to 23, 12% at
    24 or more.

Owner: retail-ops. Active 2026-01-11 to 2026-12-31 inclusive; outside that window the rule never
applies. The discount is rounded to cents, half up, once per rule.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal

from promos.base import Rule, RuleError
from promos.cart import Cart
from promos.money import ZERO, cents, percent

CODE = "P12-ELECTR"
ACTIVE_FROM = date(2026, 1, 11)
ACTIVE_UNTIL = date(2026, 12, 31)
TIERS = ((6, Decimal("4")), (12, Decimal("8")), (24, Decimal("12")))  # (minimum units, percent)


@dataclass(frozen=True)
class Params:
    sku: str

    def validate(self) -> None:
        if not self.sku:
            raise RuleError(f"{CODE}: sku required")


PARAMS = Params(sku="ELE-8030")

def _tier_percent(quantity: int) -> Decimal:
    """Percent for `quantity` units: the highest tier whose minimum the quantity reaches."""
    for minimum, pct in reversed(TIERS):
        if quantity >= minimum:
            return pct
    return ZERO


class ElectronicsVolumeRule(Rule):
    code = CODE
    title = "Volume pricing ELE-8030"

    def __init__(self, params: Params = PARAMS) -> None:
        params.validate()
        self.params = params

    def active_on(self, day: date) -> bool:
        return ACTIVE_FROM <= day <= ACTIVE_UNTIL

    def applies(self, cart: Cart) -> bool:
        if not self.active_on(cart.placed_on):
            return False
        return _tier_percent(cart.quantity_of(self.params.sku)) > 0

    def discount(self, cart: Cart) -> Decimal:
        if not self.applies(cart):
            return ZERO
        qty = cart.quantity_of(self.params.sku)
        return cents(percent(qty * cart.unit_price_of(self.params.sku), _tier_percent(qty)))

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


RULE = ElectronicsVolumeRule()
