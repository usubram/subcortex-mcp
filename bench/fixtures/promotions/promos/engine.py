"""Promotion engine: discovers rules, applies them to a cart, caps the total.

Every module in promos.rules exposes RULE. All applicable rules stack; the combined
discount never exceeds the cart subtotal (the last rules in code order are trimmed first).
"""

from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass
from decimal import Decimal

import promos.rules
from promos.base import Rule
from promos.cart import Cart
from promos.money import ZERO


@dataclass(frozen=True)
class Applied:
    code: str
    amount: Decimal


def load_rules() -> list[Rule]:
    rules: list[Rule] = []
    for info in sorted(pkgutil.iter_modules(promos.rules.__path__), key=lambda i: i.name):
        module = importlib.import_module(f"promos.rules.{info.name}")
        rule = getattr(module, "RULE", None)
        if isinstance(rule, Rule):
            rules.append(rule)
    return sorted(rules, key=lambda r: r.code)


def apply(cart: Cart, rules: list[Rule] | None = None) -> list[Applied]:
    applied: list[Applied] = []
    remaining = cart.subtotal
    for rule in rules if rules is not None else load_rules():
        amount = rule.discount(cart)
        if amount <= 0 or remaining <= 0:
            continue
        amount = min(amount, remaining)
        remaining -= amount
        applied.append(Applied(rule.code, amount))
    return applied


def total_discount(cart: Cart, rules: list[Rule] | None = None) -> Decimal:
    return sum((a.amount for a in apply(cart, rules)), ZERO)


def receipt_lines(cart: Cart, rules: list[Rule] | None = None) -> list[str]:
    out = [f"subtotal {cart.subtotal:.2f}"]
    for a in apply(cart, rules):
        out.append(f"  {a.code:<18} -{a.amount:.2f}")
    out.append(f"total {cart.subtotal - total_discount(cart, rules):.2f}")
    return out
