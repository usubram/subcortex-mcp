"""Product catalog: SKUs, unit prices, tax classes and availability windows."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

from orders.money import MoneyError, to_decimal

TAX_CLASSES = ("standard", "reduced", "exempt")


class CatalogError(LookupError):
    """Unknown SKU or invalid catalog row."""


@dataclass(frozen=True)
class Product:
    sku: str
    name: str
    unit_price: Decimal
    tax_class: str = "standard"
    available_from: date | None = None
    available_until: date | None = None
    tags: frozenset[str] = field(default_factory=frozenset)

    def is_available(self, on: date) -> bool:
        if self.available_from and on < self.available_from:
            return False
        if self.available_until and on > self.available_until:
            return False
        return True


class Catalog:
    """In-memory catalog keyed by SKU (case-insensitive)."""

    def __init__(self, products: list[Product] | None = None) -> None:
        self._by_sku: dict[str, Product] = {}
        for p in products or []:
            self.add(p)

    def add(self, product: Product) -> None:
        if product.tax_class not in TAX_CLASSES:
            raise CatalogError(f"{product.sku}: unknown tax class {product.tax_class!r}")
        if product.unit_price < 0:
            raise CatalogError(f"{product.sku}: negative price")
        self._by_sku[product.sku.upper()] = product

    def get(self, sku: str) -> Product:
        try:
            return self._by_sku[sku.upper()]
        except KeyError:
            raise CatalogError(f"unknown SKU {sku!r}") from None

    def __contains__(self, sku: object) -> bool:
        return isinstance(sku, str) and sku.upper() in self._by_sku

    def __len__(self) -> int:
        return len(self._by_sku)

    def with_tag(self, tag: str) -> list[Product]:
        return sorted((p for p in self._by_sku.values() if tag in p.tags), key=lambda p: p.sku)

    @classmethod
    def from_csv(cls, text: str) -> "Catalog":
        """Columns: sku,name,unit_price,tax_class,available_from,available_until,tags (tags `;`-separated)."""
        catalog = cls()
        reader = csv.DictReader(io.StringIO(text))
        for line_no, row in enumerate(reader, start=2):
            try:
                catalog.add(
                    Product(
                        sku=row["sku"].strip(),
                        name=row["name"].strip(),
                        unit_price=to_decimal(row["unit_price"]),
                        tax_class=(row.get("tax_class") or "standard").strip(),
                        available_from=_date(row.get("available_from")),
                        available_until=_date(row.get("available_until")),
                        tags=frozenset(t.strip() for t in (row.get("tags") or "").split(";") if t.strip()),
                    )
                )
            except (KeyError, MoneyError, ValueError) as exc:
                raise CatalogError(f"line {line_no}: {exc}") from exc
        return catalog


def _date(raw: str | None) -> date | None:
    raw = (raw or "").strip()
    return date.fromisoformat(raw) if raw else None
