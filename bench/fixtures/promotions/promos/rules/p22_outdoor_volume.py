"""Volume pricing OUT-7127

Rule (signed off by finance, ticket FIN-3684):
    OUT-7127 volume pricing: 5% off the OUT-7127 line at 10 to 24 units, 10% at 25 to 49, 15% at
    50 or more.

Owner: pricing-team. Active 2026-01-11 to 2026-12-23 inclusive; outside that window the rule never
applies. The discount is rounded to cents, half up, once per rule.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal

from promos.base import Rule, RuleError
from promos.cart import Cart
from promos.money import ZERO, cents, percent

CODE = "P22-OUTDOO"
ACTIVE_FROM = date(2026, 1, 11)
ACTIVE_UNTIL = date(2026, 12, 23)
TIERS = ((10, Decimal("5")), (25, Decimal("10")), (50, Decimal("15")))  # (minimum units, percent)


@dataclass(frozen=True)
class Params:
    sku: str

    def validate(self) -> None:
        if not self.sku:
            raise RuleError(f"{CODE}: sku required")


PARAMS = Params(sku="OUT-7127")

def _tier_percent(quantity: int) -> Decimal:
    """Percent for `quantity` units: the highest tier whose minimum the quantity reaches."""
    for minimum, pct in reversed(TIERS):
        if quantity >= minimum:
            return pct
    return ZERO


class OutdoorVolumeRule(Rule):
    code = CODE
    title = "Volume pricing OUT-7127"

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


RULE = OutdoorVolumeRule()
