"""Base class for promotion rules."""

from __future__ import annotations

from decimal import Decimal

from promos.cart import Cart


class RuleError(ValueError):
    """Invalid rule parameters."""


class Rule:
    """A promotion. Subclasses set `code` and `title` and implement applies() and discount().

    discount() returns the rule's discount for the cart, already rounded to cents, and
    returns 0 whenever applies() is false. Rules never look at other rules: stacking and
    the overall cap are the engine's job.
    """

    code: str = ""
    title: str = ""

    def applies(self, cart: Cart) -> bool:  # pragma: no cover - abstract
        raise NotImplementedError

    def discount(self, cart: Cart) -> Decimal:  # pragma: no cover - abstract
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.code}>"
