"""Cart model shared by every promotion rule."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

from promos.money import ZERO


@dataclass(frozen=True)
class Line:
    sku: str
    category: str
    unit_price: Decimal
    quantity: int

    @property
    def total(self) -> Decimal:
        return self.unit_price * self.quantity


@dataclass(frozen=True)
class Cart:
    lines: tuple[Line, ...]
    placed_on: date
    customer_id: str = "C-0001"
    region: str = "US-CA"
    first_order: bool = False
    tags: frozenset[str] = field(default_factory=frozenset)

    @property
    def subtotal(self) -> Decimal:
        return sum((line.total for line in self.lines), ZERO)

    def quantity_of(self, sku: str) -> int:
        return sum(line.quantity for line in self.lines if line.sku == sku)

    def unit_price_of(self, sku: str) -> Decimal:
        for line in self.lines:
            if line.sku == sku:
                return line.unit_price
        return ZERO

    def lines_in(self, category: str) -> list[Line]:
        return [line for line in self.lines if line.category == category]

    def subtotal_of(self, category: str) -> Decimal:
        return sum((line.total for line in self.lines_in(category)), ZERO)
