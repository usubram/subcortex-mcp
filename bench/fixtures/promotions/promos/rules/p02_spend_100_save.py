"""$15.00 off orders of $100.00+

Rule (signed off by finance, ticket FIN-2500):
    $15.00 off when the cart subtotal, not counting gift cards (category 'giftcard'), is at
    least $100.00.

Owner: seasonal. Active 2026-01-02 to 2026-12-26 inclusive; outside that window the rule never
applies. The discount is rounded to cents, half up, once per rule.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal

from promos.base import Rule, RuleError
from promos.cart import Cart
from promos.money import ZERO, cents, percent

CODE = "P02-SPEND"
ACTIVE_FROM = date(2026, 1, 2)
ACTIVE_UNTIL = date(2026, 12, 26)
EXCLUDED_CATEGORIES = ("giftcard",)


@dataclass(frozen=True)
class Params:
    amount: Decimal
    minimum: Decimal

    def validate(self) -> None:
        if self.amount <= 0 or self.amount > self.minimum:
            raise RuleError(f"{CODE}: amount must be positive and at most the minimum")


PARAMS = Params(amount=Decimal("15.00"), minimum=Decimal("100.00"))

def _qualifying_subtotal(cart: Cart) -> Decimal:
    """Cart subtotal used for the threshold test."""
    return sum((line.total for line in cart.lines if line.category not in EXCLUDED_CATEGORIES), ZERO)


class Spend100SaveRule(Rule):
    code = CODE
    title = "$15.00 off orders of $100.00+"

    def __init__(self, params: Params = PARAMS) -> None:
        params.validate()
        self.params = params

    def active_on(self, day: date) -> bool:
        return ACTIVE_FROM <= day <= ACTIVE_UNTIL

    def applies(self, cart: Cart) -> bool:
        if not self.active_on(cart.placed_on):
            return False
        return _qualifying_subtotal(cart) >= self.params.minimum

    def discount(self, cart: Cart) -> Decimal:
        if not self.applies(cart):
            return ZERO
        return cents(min(self.params.amount, _qualifying_subtotal(cart)))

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


RULE = Spend100SaveRule()
