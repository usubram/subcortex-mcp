"""Daily sales report: totals by region, tax class and SKU, for the finance export."""

from __future__ import annotations

import csv
import io
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from orders.catalog import Catalog
from orders.money import ZERO, format_money, sum_money
from orders.pricing import Order, Quote, quote


@dataclass
class RegionTotals:
    region: str
    orders: int = 0
    net: Decimal = ZERO
    tax: Decimal = ZERO

    @property
    def gross(self) -> Decimal:
        return self.net + self.tax


@dataclass
class DailyReport:
    day: date
    by_region: dict[str, RegionTotals]
    by_sku_units: dict[str, int]
    by_tax_class_net: dict[str, Decimal]
    failed: list[tuple[int, str]]

    @property
    def net(self) -> Decimal:
        return sum_money(r.net for r in self.by_region.values())

    @property
    def tax(self) -> Decimal:
        return sum_money(r.tax for r in self.by_region.values())


def build_daily_report(day: date, orders: list[Order], catalog: Catalog) -> DailyReport:
    """Quote every order placed on `day`; orders that fail to price are listed, not raised."""
    by_region: dict[str, RegionTotals] = {}
    units: dict[str, int] = defaultdict(int)
    by_class: dict[str, Decimal] = defaultdict(lambda: ZERO)
    failed: list[tuple[int, str]] = []
    for index, order in enumerate(orders):
        if order.placed_on != day:
            continue
        try:
            q: Quote = quote(order, catalog)
        except (LookupError, ValueError) as exc:
            failed.append((index, str(exc)))
            continue
        totals = by_region.setdefault(order.region, RegionTotals(order.region))
        totals.orders += 1
        totals.net += q.net
        totals.tax += q.tax
        for line in q.lines:
            units[line.sku] += line.quantity
            by_class[catalog.get(line.sku).tax_class] += line.net
    return DailyReport(day, by_region, dict(units), dict(by_class), failed)


def to_csv(report: DailyReport) -> str:
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["day", "region", "orders", "net", "tax", "gross"])
    for region in sorted(report.by_region):
        r = report.by_region[region]
        writer.writerow([report.day.isoformat(), region, r.orders, f"{r.net:.2f}", f"{r.tax:.2f}", f"{r.gross:.2f}"])
    writer.writerow([report.day.isoformat(), "ALL", sum(r.orders for r in report.by_region.values()),
                     f"{report.net:.2f}", f"{report.tax:.2f}", f"{report.net + report.tax:.2f}"])
    return out.getvalue()


def summary_lines(report: DailyReport) -> list[str]:
    lines = [f"Sales for {report.day.isoformat()}"]
    for region in sorted(report.by_region):
        r = report.by_region[region]
        lines.append(f"  {region:<6} {r.orders:>4} orders  net {format_money(r.net):>12}  tax {format_money(r.tax):>10}")
    top = sorted(report.by_sku_units.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    if top:
        lines.append("  top SKUs: " + ", ".join(f"{sku} x{n}" for sku, n in top))
    if report.failed:
        lines.append(f"  {len(report.failed)} order(s) failed to price")
    return lines
