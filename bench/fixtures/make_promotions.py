"""Generate the `promotions` fixture: a mid-size codebase whose audit needs reading everything.

    python bench/fixtures/make_promotions.py

Writes (deterministically; fixed seed):
  fixtures/promotions/promos/{cart,money,base,engine}.py   shared code (clean)
  fixtures/promotions/promos/rules/pNN_*.py                60 rule modules, ~130 lines each
  fixtures/promotions/tests/test_engine.py                 visible tests (pass before and after the fix)
  hidden/promotions/hidden_test_rules.py                   scoring tests, never shown to the agent
  hidden/promotions/bugs.json                              which modules carry a planted bug

Every rule module opens with the business rule as signed off. Six modules contradict their
own docstring, each in a different way (a boundary, a weekday set, a grouping formula, a
missing cap, an excluded category, min vs max), so no single grep finds them: the audit
needs every module read against its docstring. The hidden tests check each rule against a
reference implementation of the docstring, so they score both fixes and regressions.
"""

from __future__ import annotations

import json
import random
import shutil
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "promotions"
HIDDEN = HERE.parent / "hidden" / "promotions"
SEED = 20261216

CATEGORIES = ["garden", "kitchen", "office", "toys", "books", "outdoor", "electronics", "apparel", "pet", "beauty"]
OWNERS = ["pricing-team", "growth", "retail-ops", "partnerships", "seasonal", "loyalty"]
PRICES = ["3.49", "4.99", "7.25", "9.90", "12.40", "15.00", "18.75", "24.99", "31.10", "45.00"]


def cents(x: Decimal) -> Decimal:
    return x.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


# ---------------------------------------------------------------------------------------- shared code

CART_PY = '''"""Cart model shared by every promotion rule."""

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
'''

MONEY_PY = '''"""Money helpers for promotions: Decimal throughout, rounded to cents half up."""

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
'''

BASE_PY = '''"""Base class for promotion rules."""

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
'''

ENGINE_PY = '''"""Promotion engine: discovers rules, applies them to a cart, caps the total.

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
'''

# ---------------------------------------------------------------------------------------- rule template

MODULE = '''"""@@TITLE@@

Rule (signed off by finance, ticket @@TICKET@@):
    @@RULE_TEXT@@

Owner: @@OWNER@@. Active @@START@@ to @@END@@ inclusive; outside that window the rule never
applies. The discount is rounded to cents, half up, once per rule.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal

from promos.base import Rule, RuleError
from promos.cart import Cart
from promos.money import ZERO, cents, percent

CODE = "@@CODE@@"
ACTIVE_FROM = date(@@START_T@@)
ACTIVE_UNTIL = date(@@END_T@@)
@@CONSTANTS@@

@dataclass(frozen=True)
class Params:
@@FIELDS@@

    def validate(self) -> None:
@@VALIDATE@@


PARAMS = Params(@@VALUES@@)

@@HELPERS@@

class @@CLS@@(Rule):
    code = CODE
    title = "@@TITLE@@"

    def __init__(self, params: Params = PARAMS) -> None:
        params.validate()
        self.params = params

    def active_on(self, day: date) -> bool:
        return ACTIVE_FROM <= day <= ACTIVE_UNTIL

    def applies(self, cart: Cart) -> bool:
        if not self.active_on(cart.placed_on):
            return False
@@APPLIES@@

    def discount(self, cart: Cart) -> Decimal:
        if not self.applies(cart):
            return ZERO
@@DISCOUNT@@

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


RULE = @@CLS@@()
'''


@dataclass
class Spec:
    module: str
    kind: str
    code: str
    title: str
    rule_text: str
    params: dict[str, object]
    bug: bool = False
    parts: dict[str, str] = field(default_factory=dict)


def ind(text: str, n: int) -> str:
    pad = " " * n
    return "\n".join(pad + ln if ln.strip() else "" for ln in text.strip("\n").splitlines())


# Each kind: rule text, code parts (clean and buggy), and a reference implementation of the text.

def kind_category_percent(p: dict, bug: bool) -> dict[str, str]:
    op = ">" if bug else ">="
    return dict(
        CONSTANTS="",
        FIELDS="category: str\npercent: Decimal\nminimum: Decimal",
        VALIDATE='if not 0 < self.percent <= 50:\n    raise RuleError(f"{CODE}: percent out of range")\n'
                 'if self.minimum < 0:\n    raise RuleError(f"{CODE}: negative minimum")',
        VALUES=f'category="{p["category"]}", percent=Decimal("{p["percent"]}"), minimum=Decimal("{p["minimum"]}")',
        HELPERS='''
def _category_base(cart: Cart, category: str) -> Decimal:
    """Subtotal of the lines in `category`: the amount the percentage applies to."""
    return cart.subtotal_of(category)
''',
        APPLIES=f"base = _category_base(cart, self.params.category)\nreturn base > 0 and base {op} self.params.minimum",
        DISCOUNT="return cents(percent(_category_base(cart, self.params.category), self.params.percent))",
    )


def ref_category_percent(p: dict, cart: dict) -> Decimal:
    base = sub_of(cart, p["category"])
    return cents(base * Decimal(p["percent"]) / 100) if base > 0 and base >= Decimal(p["minimum"]) else Decimal(0)


def kind_bxgy(p: dict, bug: bool) -> dict[str, str]:
    groups = "qty // self.params.buy" if bug else "qty // (self.params.buy + self.params.free)"
    return dict(
        CONSTANTS="",
        FIELDS="sku: str\nbuy: int\nfree: int",
        VALIDATE='if self.buy < 1 or self.free < 1:\n    raise RuleError(f"{CODE}: buy and free must be positive")',
        VALUES=f'sku="{p["sku"]}", buy={p["buy"]}, free={p["free"]}',
        HELPERS='''
def _unit_price(cart: Cart, sku: str) -> Decimal:
    """Price of one unit of `sku` in this cart (all units of a SKU share one price)."""
    return cart.unit_price_of(sku)
''',
        APPLIES="return cart.quantity_of(self.params.sku) >= self.params.buy + self.params.free",
        DISCOUNT=f"qty = cart.quantity_of(self.params.sku)\ngroups = {groups}\n"
                 "return cents(groups * self.params.free * _unit_price(cart, self.params.sku))",
    )


def ref_bxgy(p: dict, cart: dict) -> Decimal:
    qty = qty_of(cart, p["sku"])
    size = p["buy"] + p["free"]
    if qty < size:
        return Decimal(0)
    return cents((qty // size) * p["free"] * price_of(cart, p["sku"]))


def kind_threshold_amount(p: dict, bug: bool) -> dict[str, str]:
    body = ("return cart.subtotal" if bug else
            "return sum((line.total for line in cart.lines if line.category not in EXCLUDED_CATEGORIES), ZERO)")
    return dict(
        CONSTANTS='EXCLUDED_CATEGORIES = ("giftcard",)\n',
        FIELDS="amount: Decimal\nminimum: Decimal",
        VALIDATE='if self.amount <= 0 or self.amount > self.minimum:\n'
                 '    raise RuleError(f"{CODE}: amount must be positive and at most the minimum")',
        VALUES=f'amount=Decimal("{p["amount"]}"), minimum=Decimal("{p["minimum"]}")',
        HELPERS=f'''
def _qualifying_subtotal(cart: Cart) -> Decimal:
    """Cart subtotal used for the threshold test."""
{ind(body, 4)}
''',
        APPLIES="return _qualifying_subtotal(cart) >= self.params.minimum",
        DISCOUNT="return cents(min(self.params.amount, _qualifying_subtotal(cart)))",
    )


def ref_threshold_amount(p: dict, cart: dict) -> Decimal:
    q = sum((Decimal(l["price"]) * l["qty"] for l in cart["lines"] if l["category"] != "giftcard"), Decimal(0))
    return cents(min(Decimal(p["amount"]), q)) if q >= Decimal(p["minimum"]) else Decimal(0)


def kind_weekend(p: dict, bug: bool) -> dict[str, str]:
    test = "cart.placed_on.weekday() > SATURDAY" if bug else "cart.placed_on.weekday() >= SATURDAY"
    return dict(
        CONSTANTS="SATURDAY = 5  # date.weekday(): Monday is 0\n",
        FIELDS="category: str\npercent: Decimal",
        VALIDATE='if not 0 < self.percent <= 50:\n    raise RuleError(f"{CODE}: percent out of range")',
        VALUES=f'category="{p["category"]}", percent=Decimal("{p["percent"]}")',
        HELPERS='''
def _is_weekend(cart: Cart) -> bool:
''' + ind(f"return {test}", 4) + "\n",
        APPLIES="return _is_weekend(cart) and cart.subtotal_of(self.params.category) > 0",
        DISCOUNT="return cents(percent(cart.subtotal_of(self.params.category), self.params.percent))",
    )


def ref_weekend(p: dict, cart: dict) -> Decimal:
    base = sub_of(cart, p["category"])
    if cart["day"].weekday() < 5 or base <= 0:
        return Decimal(0)
    return cents(base * Decimal(p["percent"]) / 100)


def kind_tiered(p: dict, bug: bool) -> dict[str, str]:
    return dict(
        CONSTANTS=f"TIERS = {tuple((q, Decimal(pc)) for q, pc in p['tiers'])!r}  # (minimum units, percent)\n"
        .replace("Decimal('", 'Decimal("').replace("')", '")'),
        FIELDS="sku: str",
        VALIDATE='if not self.sku:\n    raise RuleError(f"{CODE}: sku required")',
        VALUES=f'sku="{p["sku"]}"',
        HELPERS='''
def _tier_percent(quantity: int) -> Decimal:
    """Percent for `quantity` units: the highest tier whose minimum the quantity reaches."""
    for minimum, pct in reversed(TIERS):
        if quantity >= minimum:
            return pct
    return ZERO
''',
        APPLIES="return _tier_percent(cart.quantity_of(self.params.sku)) > 0",
        DISCOUNT="qty = cart.quantity_of(self.params.sku)\n"
                 "return cents(percent(qty * cart.unit_price_of(self.params.sku), _tier_percent(qty)))",
    )


def ref_tiered(p: dict, cart: dict) -> Decimal:
    qty = qty_of(cart, p["sku"])
    pct = Decimal(0)
    for minimum, pc in p["tiers"]:
        if qty >= minimum:
            pct = Decimal(pc)
    return cents(qty * price_of(cart, p["sku"]) * pct / 100)


def kind_first_order(p: dict, bug: bool) -> dict[str, str]:
    disc = "return cents(self.params.amount)" if bug else "return cents(min(self.params.amount, cart.subtotal))"
    return dict(
        CONSTANTS="",
        FIELDS="amount: Decimal",
        VALIDATE='if self.amount <= 0:\n    raise RuleError(f"{CODE}: amount must be positive")',
        VALUES=f'amount=Decimal("{p["amount"]}")',
        HELPERS='''
def _is_first_order(cart: Cart) -> bool:
    """The storefront marks a customer's first completed checkout."""
    return cart.first_order
''',
        APPLIES="return _is_first_order(cart) and cart.subtotal > 0",
        DISCOUNT=disc,
    )


def ref_first_order(p: dict, cart: dict) -> Decimal:
    sub = sum((Decimal(l["price"]) * l["qty"] for l in cart["lines"]), Decimal(0))
    return cents(min(Decimal(p["amount"]), sub)) if cart["first_order"] and sub > 0 else Decimal(0)


def kind_bundle(p: dict, bug: bool) -> dict[str, str]:
    fn = "max" if bug else "min"
    return dict(
        CONSTANTS="",
        FIELDS="sku_a: str\nsku_b: str\namount: Decimal",
        VALIDATE='if self.sku_a == self.sku_b:\n    raise RuleError(f"{CODE}: a bundle needs two SKUs")\n'
                 'if self.amount <= 0:\n    raise RuleError(f"{CODE}: amount must be positive")',
        VALUES=f'sku_a="{p["a"]}", sku_b="{p["b"]}", amount=Decimal("{p["amount"]}")',
        HELPERS=f'''
def _complete_sets(cart: Cart, sku_a: str, sku_b: str) -> int:
    """Number of bundles the cart contains."""
    return {fn}(cart.quantity_of(sku_a), cart.quantity_of(sku_b))
''',
        APPLIES="return cart.quantity_of(self.params.sku_a) > 0 and cart.quantity_of(self.params.sku_b) > 0",
        DISCOUNT="return cents(_complete_sets(cart, self.params.sku_a, self.params.sku_b) * self.params.amount)",
    )


def ref_bundle(p: dict, cart: dict) -> Decimal:
    qa, qb = qty_of(cart, p["a"]), qty_of(cart, p["b"])
    return cents(min(qa, qb) * Decimal(p["amount"])) if qa > 0 and qb > 0 else Decimal(0)


def kind_region(p: dict, bug: bool) -> dict[str, str]:
    return dict(
        CONSTANTS=f"EXCLUDED_REGIONS = {tuple(p['regions'])!r}\n".replace("'", '"'),
        FIELDS="category: str\npercent: Decimal",
        VALIDATE='if not 0 < self.percent <= 50:\n    raise RuleError(f"{CODE}: percent out of range")',
        VALUES=f'category="{p["category"]}", percent=Decimal("{p["percent"]}")',
        HELPERS='''
def _region_allowed(cart: Cart) -> bool:
    return cart.region not in EXCLUDED_REGIONS
''',
        APPLIES="return _region_allowed(cart) and cart.subtotal_of(self.params.category) > 0",
        DISCOUNT="return cents(percent(cart.subtotal_of(self.params.category), self.params.percent))",
    )


def ref_region(p: dict, cart: dict) -> Decimal:
    base = sub_of(cart, p["category"])
    return cents(base * Decimal(p["percent"]) / 100) if cart["region"] not in p["regions"] and base > 0 else Decimal(0)


def sub_of(cart: dict, category: str) -> Decimal:
    return sum((Decimal(l["price"]) * l["qty"] for l in cart["lines"] if l["category"] == category), Decimal(0))


def qty_of(cart: dict, sku: str) -> int:
    return sum(l["qty"] for l in cart["lines"] if l["sku"] == sku)


def price_of(cart: dict, sku: str) -> Decimal:
    return next((Decimal(l["price"]) for l in cart["lines"] if l["sku"] == sku), Decimal(0))


KINDS = {
    "category_percent": (kind_category_percent, ref_category_percent),
    "bxgy": (kind_bxgy, ref_bxgy),
    "threshold_amount": (kind_threshold_amount, ref_threshold_amount),
    "weekend": (kind_weekend, ref_weekend),
    "tiered": (kind_tiered, ref_tiered),
    "first_order": (kind_first_order, ref_first_order),
    "bundle": (kind_bundle, ref_bundle),
    "region": (kind_region, ref_region),
}
# One planted bug per kind except tiered and region (clean controls the audit must leave alone).
BUGGED_KINDS = ["category_percent", "bxgy", "threshold_amount", "weekend", "first_order", "bundle"]


# ---------------------------------------------------------------------------------------- specs

def make_specs(rng: random.Random) -> tuple[list[Spec], dict[str, tuple[str, str, str]]]:
    skus: dict[str, tuple[str, str, str]] = {}  # sku -> (category, price, name)
    for cat in CATEGORIES:
        for _ in range(4):
            sku = f"{cat[:3].upper()}-{rng.randint(1000, 9999)}"
            skus[sku] = (cat, rng.choice(PRICES), f"{cat} item {sku[-4:]}")
    by_cat = {c: [s for s, v in skus.items() if v[0] == c] for c in CATEGORIES}

    order = list(KINDS) * 8  # 64, trimmed to 60 below
    rng.shuffle(order)
    order = order[:60]
    # make sure every bugged kind occurs
    for k in BUGGED_KINDS:
        if k not in order:
            order[order.index(next(x for x in order if order.count(x) > 4))] = k
    specs: list[Spec] = []
    bug_slots: dict[str, int] = {}
    for kind in BUGGED_KINDS:
        idxs = [i for i, k in enumerate(order) if k == kind]
        bug_slots[kind] = rng.choice(idxs[1:] if len(idxs) > 1 else idxs)  # never the first of its kind
    for i, kind in enumerate(order):
        cat = rng.choice(CATEGORIES)
        sku = rng.choice(by_cat[cat])
        pct = rng.choice(["5", "10", "12.5", "15", "20"])
        if kind == "category_percent":
            p = {"category": cat, "percent": pct, "minimum": rng.choice(["25.00", "40.00", "50.00", "75.00"])}
            title = f"{pct}% off {cat} over ${p['minimum']}"
            text = (f"{pct}% off every {cat} item when the cart's {cat} subtotal is at least "
                    f"${p['minimum']}.")
            slug = f"{cat}_spend_percent"
        elif kind == "bxgy":
            b, f = rng.choice([(2, 1), (3, 1), (3, 2), (4, 1)])
            p = {"sku": sku, "buy": b, "free": f}
            title = f"Buy {b} get {f} free: {sku}"
            text = (f"Buy {b} {sku}, get {f} free: in every complete group of {b + f} units of {sku}, "
                    f"{f} of them are free. Partial groups get nothing.")
            slug = f"{cat}_buy{b}_get{f}"
        elif kind == "threshold_amount":
            mn = rng.choice(["60.00", "80.00", "100.00", "150.00"])
            p = {"amount": rng.choice(["5.00", "10.00", "15.00"]), "minimum": mn}
            title = f"${p['amount']} off orders of ${mn}+"
            text = (f"${p['amount']} off when the cart subtotal, not counting gift cards (category "
                    f"'giftcard'), is at least ${mn}.")
            slug = f"spend_{mn.split('.')[0]}_save"
        elif kind == "weekend":
            p = {"category": cat, "percent": pct}
            title = f"Weekend {cat} {pct}%"
            text = f"{pct}% off {cat} items on Saturdays and Sundays."
            slug = f"{cat}_weekend"
        elif kind == "tiered":
            t = rng.choice([[(10, "5"), (25, "10"), (50, "15")], [(6, "4"), (12, "8"), (24, "12")]])
            p = {"sku": sku, "tiers": t}
            title = f"Volume pricing {sku}"
            text = (f"{sku} volume pricing: {t[0][1]}% off the {sku} line at {t[0][0]} to {t[1][0] - 1} units, "
                    f"{t[1][1]}% at {t[1][0]} to {t[2][0] - 1}, {t[2][1]}% at {t[2][0]} or more.")
            slug = f"{cat}_volume"
        elif kind == "first_order":
            p = {"amount": rng.choice(["10.00", "15.00", "20.00", "25.00"])}
            title = f"First order ${p['amount']} off"
            text = f"${p['amount']} off a customer's first order, never more than the order subtotal."
            slug = "first_order_welcome"
        elif kind == "bundle":
            a, b = rng.sample(sorted(skus), 2)
            p = {"a": a, "b": b, "amount": rng.choice(["3.00", "5.00", "7.50"])}
            title = f"Bundle {a} + {b}"
            text = f"${p['amount']} off for each complete pair of one {a} and one {b} in the cart."
            slug = f"bundle_{a[:3].lower()}_{b[:3].lower()}"
        else:
            regions = sorted(rng.sample(["US-NY", "US-TX", "DE", "FR", "UK", "CA-QC"], 2))
            p = {"category": cat, "percent": pct, "regions": regions}
            title = f"{cat} {pct}% (not {' / '.join(regions)})"
            text = f"{pct}% off {cat} items, except in {' and '.join(regions)}, where this promotion does not run."
            slug = f"{cat}_regional"
        module = f"p{i + 1:02d}_{slug}"
        code = f"P{i + 1:02d}-{slug.split('_')[0].upper()[:6]}"
        specs.append(Spec(module, kind, code, title, text, p, bug=(bug_slots.get(kind) == i)))
    return specs, skus


def render(spec: Spec, rng: random.Random | None = None) -> str:
    # per-module generator: the docstring depends only on the module, never on the bug flag
    rng = random.Random(f"{SEED}-{spec.module}")
    builder, _ = KINDS[spec.kind]
    parts = builder(spec.params, spec.bug)
    start = date(2026, 1, 1) + timedelta(days=rng.randint(0, 20))
    end = date(2026, 12, 31) - timedelta(days=rng.randint(0, 10))
    repl = {
        "TITLE": spec.title.replace('"', "'"), "TICKET": f"FIN-{rng.randint(1200, 4999)}",
        "RULE_TEXT": spec.rule_text, "OWNER": rng.choice(OWNERS),
        "START": start.isoformat(), "END": end.isoformat(),
        "START_T": f"{start.year}, {start.month}, {start.day}", "END_T": f"{end.year}, {end.month}, {end.day}",
        "CODE": spec.code, "CLS": "".join(w.capitalize() for w in spec.module.split("_")[1:]) + "Rule",
        "CONSTANTS": parts["CONSTANTS"], "FIELDS": ind(parts["FIELDS"], 4),
        "VALIDATE": ind(parts["VALIDATE"], 8), "VALUES": parts["VALUES"], "HELPERS": parts["HELPERS"].strip("\n") + "\n",
        "APPLIES": ind(parts["APPLIES"], 8), "DISCOUNT": ind(parts["DISCOUNT"], 8),
    }
    text = MODULE
    for k, v in repl.items():
        text = text.replace(f"@@{k}@@", v)
    # wrap the long rule text at ~92 columns, keeping its indent
    out_lines = []
    for ln in text.splitlines():
        if ln.startswith("    ") and ln.strip() == spec.rule_text and len(ln) > 96:
            words, cur = spec.rule_text.split(), "   "
            for w in words:
                if len(cur) + 1 + len(w) > 96:
                    out_lines.append(cur)
                    cur = "   "
                cur += " " + w
            out_lines.append(cur)
        else:
            out_lines.append(ln)
    return "\n".join(out_lines) + "\n"


# ---------------------------------------------------------------------------------------- test carts

def line(sku: str, qty: int, skus: dict) -> dict:
    cat, price, _ = skus[sku]
    return {"sku": sku, "category": cat, "price": price, "qty": qty}


SAT = date(2026, 6, 13)
SUN = date(2026, 6, 14)
FRI = date(2026, 6, 12)
WED = date(2026, 6, 10)


def cart(lines: list[dict], day: date = WED, region: str = "US-CA", first: bool = False) -> dict:
    return {"lines": lines, "day": day, "region": region, "first_order": first}


def cases_for(spec: Spec, skus: dict, rng: random.Random) -> list[dict]:
    p = spec.params
    other = [s for s in skus if skus[s][0] not in (p.get("category"),)]
    filler = line(rng.choice(other), 1, skus)
    k = spec.kind
    cs: list[dict] = [cart([filler])]
    if k in ("category_percent", "weekend", "region"):
        cat = p["category"]
        sku = next(s for s in skus if skus[s][0] == cat)
        price = Decimal(skus[sku][1])
        cs += [cart([line(sku, 1, skus), filler]), cart([line(sku, 7, skus)])]
        if k == "category_percent":
            # exactly at the minimum: build it from a synthetic line priced at the minimum
            cs.append(cart([{"sku": sku, "category": cat, "price": p["minimum"], "qty": 1}, filler]))
            cs.append(cart([{"sku": sku, "category": cat, "price": str(Decimal(p["minimum"]) - Decimal("0.01")),
                             "qty": 1}, filler]))
            n = int(Decimal(p["minimum"]) / price) + 2
            cs.append(cart([line(sku, n, skus), filler]))
        if k == "weekend":
            cs += [cart([line(sku, 3, skus)], day=SAT), cart([line(sku, 3, skus), filler], day=SUN),
                   cart([line(sku, 3, skus)], day=FRI), cart([filler], day=SAT)]
        if k == "region":
            cs += [cart([line(sku, 2, skus)], region=r) for r in p["regions"]]
            cs += [cart([line(sku, 2, skus)], region="US-WA")]
    elif k == "bxgy":
        size = p["buy"] + p["free"]
        for q in sorted({1, size - 1, size, size + 1, 2 * size, p["buy"] * size, 3 * size + 1}):
            cs.append(cart([line(p["sku"], q, skus), filler]))
    elif k == "threshold_amount":
        mn = Decimal(p["minimum"])
        sku = rng.choice([s for s in skus])
        cs.append(cart([{"sku": sku, "category": skus[sku][0], "price": str(mn), "qty": 1}]))
        cs.append(cart([{"sku": sku, "category": skus[sku][0], "price": str(mn - Decimal("0.01")), "qty": 1}]))
        cs.append(cart([{"sku": sku, "category": skus[sku][0], "price": str(mn - 20), "qty": 1},
                        {"sku": "GIFT-50", "category": "giftcard", "price": "50.00", "qty": 1}]))
        cs.append(cart([{"sku": sku, "category": skus[sku][0], "price": str(mn + 5), "qty": 1},
                        {"sku": "GIFT-25", "category": "giftcard", "price": "25.00", "qty": 2}]))
    elif k == "tiered":
        for q in sorted({1, *(t[0] - 1 for t in p["tiers"]), *(t[0] for t in p["tiers"]), p["tiers"][-1][0] + 7}):
            cs.append(cart([line(p["sku"], q, skus), filler]))
    elif k == "first_order":
        amt = Decimal(p["amount"])
        cs += [cart([filler], first=True), cart([line(s, 6, skus) for s in list(skus)[:3]], first=True),
               cart([line(s, 6, skus) for s in list(skus)[:3]], first=False),
               cart([{"sku": "SMALL-1", "category": "office", "price": str(amt - Decimal("3.50")), "qty": 1}], first=True)]
    elif k == "bundle":
        a, b = p["a"], p["b"]
        for qa, qb in [(1, 0), (1, 1), (2, 1), (1, 3), (3, 3), (4, 2)]:
            ls = [line(a, qa, skus)] + ([line(b, qb, skus)] if qb else [])
            cs.append(cart(ls + [filler]))
    # outside the validity window
    cs.append(cart(cs[1]["lines"] if len(cs) > 1 else [filler], day=date(2025, 12, 31)))
    _, ref = KINDS[k]
    out = []
    for c in cs:
        expected = ref(p, c) if c["day"] >= date(2026, 1, 21) or c["day"] == WED else Decimal(0)
        if c["day"].year == 2025:
            expected = Decimal(0)
        out.append({"cart": {**c, "day": c["day"].isoformat()}, "expected": str(expected)})
    return out


HIDDEN_TEST = '''"""Hidden scoring tests: each rule against a reference implementation of its docstring.

Generated by bench/fixtures/make_promotions.py. Copied into the work tree only after the
agent has finished; never visible to it.
"""

import json
import unittest
from datetime import date
from decimal import Decimal

from promos.cart import Cart, Line

CASES = json.loads(r"""@@CASES@@""")


def _cart(c):
    return Cart(
        lines=tuple(Line(l["sku"], l["category"], Decimal(l["price"]), l["qty"]) for l in c["lines"]),
        placed_on=date.fromisoformat(c["day"]),
        region=c["region"],
        first_order=c["first_order"],
    )


class HiddenRuleTests(unittest.TestCase):
    pass


def _make(module, cases):
    def test(self):
        import importlib
        rule = importlib.import_module(f"promos.rules.{module}").RULE
        for i, case in enumerate(cases):
            with self.subTest(case=i):
                self.assertEqual(rule.discount(_cart(case["cart"])), Decimal(case["expected"]))
    return test


for _module, _cases in CASES.items():
    setattr(HiddenRuleTests, f"test_{_module}", _make(_module, _cases))


if __name__ == "__main__":
    unittest.main()
'''

VISIBLE_TEST = '''import unittest
from datetime import date
from decimal import Decimal

from promos import engine
from promos.cart import Cart, Line

WED = date(2026, 6, 10)


class EngineTests(unittest.TestCase):
    def test_discovers_every_rule(self):
        rules = engine.load_rules()
        self.assertEqual(len(rules), 60)
        self.assertEqual(len({r.code for r in rules}), 60)

    def test_every_rule_documents_its_business_rule(self):
        import importlib
        import pkgutil

        import promos.rules

        for info in pkgutil.iter_modules(promos.rules.__path__):
            doc = importlib.import_module(f"promos.rules.{info.name}").__doc__ or ""
            self.assertIn("Rule (signed off by finance", doc, info.name)

    def test_empty_cart_gets_nothing(self):
        self.assertEqual(engine.total_discount(Cart(lines=(), placed_on=WED)), Decimal(0))

    def test_total_never_exceeds_subtotal(self):
        cart = Cart(lines=(Line("X-1", "office", Decimal("0.50"), 1),), placed_on=WED, first_order=True)
        self.assertLessEqual(engine.total_discount(cart), cart.subtotal)

    def test_receipt_shape(self):
        cart = Cart(lines=(Line("X-1", "office", Decimal("10.00"), 2),), placed_on=WED)
        lines = engine.receipt_lines(cart)
        self.assertTrue(lines[0].startswith("subtotal 20.00"))
        self.assertTrue(lines[-1].startswith("total "))

    def test_rules_never_discount_outside_their_window(self):
        cart = Cart(lines=(Line("X-1", "office", Decimal("99.00"), 30),), placed_on=date(2025, 6, 1),
                    first_order=True)
        self.assertEqual(engine.total_discount(cart), Decimal(0))


if __name__ == "__main__":
    unittest.main()
'''


def main() -> None:
    rng = random.Random(SEED)
    specs, skus = make_specs(rng)
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "promos" / "rules").mkdir(parents=True)
    (OUT / "tests").mkdir()
    (OUT / ".gitignore").write_text("__pycache__/\n*.pyc\n")
    (OUT / "promos" / "__init__.py").write_text('"""Storefront promotions."""\n')
    (OUT / "promos" / "rules" / "__init__.py").write_text('"""One module per promotion; each exposes RULE."""\n')
    for name, body in {"cart": CART_PY, "money": MONEY_PY, "base": BASE_PY, "engine": ENGINE_PY}.items():
        (OUT / "promos" / f"{name}.py").write_text(body)
    (OUT / "tests" / "__init__.py").write_text("")
    (OUT / "tests" / "test_engine.py").write_text(VISIBLE_TEST)
    cases: dict[str, list] = {}
    for spec in specs:
        (OUT / "promos" / "rules" / f"{spec.module}.py").write_text(render(spec, rng))
        cases[spec.module] = cases_for(spec, skus, rng)
    HIDDEN.mkdir(parents=True, exist_ok=True)
    (HIDDEN / "hidden_test_rules.py").write_text(HIDDEN_TEST.replace("@@CASES@@", json.dumps(cases, indent=1)))
    bugs = {s.module: s.kind for s in specs if s.bug}
    (HIDDEN / "bugs.json").write_text(json.dumps(bugs, indent=2) + "\n")
    total = sum(len(p.read_text().splitlines()) for p in OUT.rglob("*.py"))
    print(f"{OUT}: {len(specs)} rules, {total} lines of Python; bugs: {bugs}")


if __name__ == "__main__":
    main()
