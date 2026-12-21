"""15% off electronics over $50.00

Rule (signed off by finance, ticket FIN-4045):
    15% off every electronics item when the cart's electronics subtotal is at least $50.00.

Owner: loyalty. Active 2026-01-07 to 2026-12-25 inclusive; outside that window the rule never
applies. The discount is rounded to cents, half up, once per rule.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal

from promos.base import Rule, RuleError
from promos.cart import Cart
from promos.money import ZERO, cents, percent

CODE = "P59-ELECTR"
ACTIVE_FROM = date(2026, 1, 7)
ACTIVE_UNTIL = date(2026, 12, 25)


@dataclass(frozen=True)
class Params:
    category: str
    percent: Decimal
    minimum: Decimal

    def validate(self) -> None:
        if not 0 < self.percent <= 50:
            raise RuleError(f"{CODE}: percent out of range")
        if self.minimum < 0:
            raise RuleError(f"{CODE}: negative minimum")


PARAMS = Params(category="electronics", percent=Decimal("15"), minimum=Decimal("50.00"))

def _category_base(cart: Cart, category: str) -> Decimal:
    """Subtotal of the lines in `category`: the amount the percentage applies to."""
    return cart.subtotal_of(category)


class ElectronicsSpendPercentRule(Rule):
    code = CODE
    title = "15% off electronics over $50.00"

    def __init__(self, params: Params = PARAMS) -> None:
        params.validate()
        self.params = params

    def active_on(self, day: date) -> bool:
        return ACTIVE_FROM <= day <= ACTIVE_UNTIL

    def applies(self, cart: Cart) -> bool:
        if not self.active_on(cart.placed_on):
            return False
        base = _category_base(cart, self.params.category)
        return base > 0 and base >= self.params.minimum

    def discount(self, cart: Cart) -> Decimal:
        if not self.applies(cart):
            return ZERO
        return cents(percent(_category_base(cart, self.params.category), self.params.percent))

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


RULE = ElectronicsSpendPercentRule()
