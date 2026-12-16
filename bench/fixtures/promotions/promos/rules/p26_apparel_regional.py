"""apparel 5% (not FR / UK)

Rule (signed off by finance, ticket FIN-2470):
    5% off apparel items, except in FR and UK, where this promotion does not run.

Owner: seasonal. Active 2026-01-13 to 2026-12-24 inclusive; outside that window the rule never
applies. The discount is rounded to cents, half up, once per rule.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal

from promos.base import Rule, RuleError
from promos.cart import Cart
from promos.money import ZERO, cents, percent

CODE = "P26-APPARE"
ACTIVE_FROM = date(2026, 1, 13)
ACTIVE_UNTIL = date(2026, 12, 24)
EXCLUDED_REGIONS = ("FR", "UK")


@dataclass(frozen=True)
class Params:
    category: str
    percent: Decimal

    def validate(self) -> None:
        if not 0 < self.percent <= 50:
            raise RuleError(f"{CODE}: percent out of range")


PARAMS = Params(category="apparel", percent=Decimal("5"))

def _region_allowed(cart: Cart) -> bool:
    return cart.region not in EXCLUDED_REGIONS


class ApparelRegionalRule(Rule):
    code = CODE
    title = "apparel 5% (not FR / UK)"

    def __init__(self, params: Params = PARAMS) -> None:
        params.validate()
        self.params = params

    def active_on(self, day: date) -> bool:
        return ACTIVE_FROM <= day <= ACTIVE_UNTIL

    def applies(self, cart: Cart) -> bool:
        if not self.active_on(cart.placed_on):
            return False
        return _region_allowed(cart) and cart.subtotal_of(self.params.category) > 0

    def discount(self, cart: Cart) -> Decimal:
        if not self.applies(cart):
            return ZERO
        return cents(percent(cart.subtotal_of(self.params.category), self.params.percent))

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


RULE = ApparelRegionalRule()
