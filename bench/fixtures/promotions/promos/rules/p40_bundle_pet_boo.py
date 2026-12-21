"""Bundle PET-3326 + BOO-6947

Rule (signed off by finance, ticket FIN-1909):
    $7.50 off for each complete pair of one PET-3326 and one BOO-6947 in the cart.

Owner: pricing-team. Active 2026-01-16 to 2026-12-22 inclusive; outside that window the rule never
applies. The discount is rounded to cents, half up, once per rule.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal

from promos.base import Rule, RuleError
from promos.cart import Cart
from promos.money import ZERO, cents, percent

CODE = "P40-BUNDLE"
ACTIVE_FROM = date(2026, 1, 16)
ACTIVE_UNTIL = date(2026, 12, 22)


@dataclass(frozen=True)
class Params:
    sku_a: str
    sku_b: str
    amount: Decimal

    def validate(self) -> None:
        if self.sku_a == self.sku_b:
            raise RuleError(f"{CODE}: a bundle needs two SKUs")
        if self.amount <= 0:
            raise RuleError(f"{CODE}: amount must be positive")


PARAMS = Params(sku_a="PET-3326", sku_b="BOO-6947", amount=Decimal("7.50"))

def _complete_sets(cart: Cart, sku_a: str, sku_b: str) -> int:
    """Number of bundles the cart contains."""
    return min(cart.quantity_of(sku_a), cart.quantity_of(sku_b))


class BundlePetBooRule(Rule):
    code = CODE
    title = "Bundle PET-3326 + BOO-6947"

    def __init__(self, params: Params = PARAMS) -> None:
        params.validate()
        self.params = params

    def active_on(self, day: date) -> bool:
        return ACTIVE_FROM <= day <= ACTIVE_UNTIL

    def applies(self, cart: Cart) -> bool:
        if not self.active_on(cart.placed_on):
            return False
        return cart.quantity_of(self.params.sku_a) > 0 and cart.quantity_of(self.params.sku_b) > 0

    def discount(self, cart: Cart) -> Decimal:
        if not self.applies(cart):
            return ZERO
        return cents(_complete_sets(cart, self.params.sku_a, self.params.sku_b) * self.params.amount)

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


RULE = BundlePetBooRule()
