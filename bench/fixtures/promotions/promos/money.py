"""Money helpers for promotions: Decimal throughout, rounded to cents half up."""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

ZERO = Decimal("0")
CENT = Decimal("0.01")


def cents(value: Decimal) -> Decimal:
    """Round to cents, half up (0.125 -> 0.13)."""
    return Decimal(value).quantize(CENT, rounding=ROUND_HALF_UP)


def percent(amount: Decimal, pct: Decimal) -> Decimal:
    """`pct` percent of `amount`, unrounded."""
    return amount * pct / Decimal(100)
