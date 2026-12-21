"""Money helpers shared by pricing, invoicing and reports.

Amounts are carried as Decimal internally and rounded to cents only at the edges:
when a line total is fixed, when tax is computed, and when a total is shown.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Iterable

CENT = Decimal("0.01")
ZERO = Decimal("0")


class MoneyError(ValueError):
    """Raised for malformed or out-of-range monetary input."""


def to_decimal(value: object) -> Decimal:
    """Parse an int, float, str or Decimal into a Decimal without float drift."""
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool):
        raise MoneyError("booleans are not amounts")
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        # repr() gives the shortest round-tripping string, so 0.1 stays 0.1
        return Decimal(repr(value))
    if isinstance(value, str):
        cleaned = value.strip().replace(",", "").lstrip("$")
        try:
            return Decimal(cleaned)
        except InvalidOperation as exc:
            raise MoneyError(f"not an amount: {value!r}") from exc
    raise MoneyError(f"unsupported amount type: {type(value).__name__}")


def round_money(value: object) -> Decimal:
    """Round to cents, half away from zero (2.675 -> 2.68, -2.675 -> -2.68)."""
    amount = to_decimal(value)
    return Decimal(str(round(float(amount), 2))).quantize(CENT)


def percent_of(amount: object, percent: object) -> Decimal:
    """`percent` percent of `amount`, unrounded."""
    return to_decimal(amount) * to_decimal(percent) / Decimal(100)


def allocate(total: object, weights: Iterable[object]) -> list[Decimal]:
    """Split `total` across `weights` in cents so the parts sum exactly to the total.

    Remainder cents go to the largest weights first (ties: earliest).
    """
    total_cents = int((to_decimal(total) / CENT).to_integral_value())
    w = [to_decimal(x) for x in weights]
    if not w:
        return []
    if any(x < 0 for x in w):
        raise MoneyError("weights must be non-negative")
    weight_sum = sum(w, ZERO)
    if weight_sum == 0:
        raise MoneyError("weights sum to zero")
    raw = [total_cents * x / weight_sum for x in w]
    floors = [int(r) for r in raw]
    remainder = total_cents - sum(floors)
    order = sorted(range(len(w)), key=lambda i: (-(raw[i] - floors[i]), -w[i], i))
    for i in order[:remainder]:
        floors[i] += 1
    return [Decimal(c) * CENT for c in floors]


def format_money(value: object, currency: str = "USD") -> str:
    """Human display: `$1,234.50` for USD, `1,234.50 EUR` otherwise."""
    amount = round_money(value)
    sign = "-" if amount < 0 else ""
    body = f"{abs(amount):,.2f}"
    if currency == "USD":
        return f"{sign}${body}"
    return f"{sign}{body} {currency}"


def sum_money(values: Iterable[object]) -> Decimal:
    """Exact sum of amounts, unrounded."""
    return sum((to_decimal(v) for v in values), ZERO)
