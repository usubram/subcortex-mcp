"""Docs and knowledge: keep documentation in step with the code.

Fixture: a small geometry/units library (`geokit/`) with a README, a usage guide and an API
reference. Five documentation statements went stale when the code changed (a renamed function,
a changed default, a renamed CLI flag, a changed return type, a removed function); the other
statements are still accurate. A second case asks for the public API inventory.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from bench.workflows.core import Case, Local, Suite, norm, prf

DISTANCE_PY = '''"""Great-circle distances."""

from __future__ import annotations

import math

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres between two points given in degrees."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial bearing from point 1 to point 2, degrees clockwise from north, in [0, 360)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def within_radius(center: tuple[float, float], points: list[tuple[float, float]], radius_km: float = 5.0) -> list[int]:
    """Indexes of `points` within `radius_km` of `center`."""
    return [i for i, (lat, lon) in enumerate(points) if haversine_km(*center, lat, lon) <= radius_km]
'''

UNITS_PY = '''"""Unit conversions."""

from __future__ import annotations

KM_PER_MILE = 1.609344
M_PER_FOOT = 0.3048


def km_to_miles(km: float, precision: int = 3) -> float:
    return round(km / KM_PER_MILE, precision)


def miles_to_km(miles: float, precision: int = 3) -> float:
    return round(miles * KM_PER_MILE, precision)


def feet_to_meters(feet: float) -> float:
    return feet * M_PER_FOOT
'''

GEOHASH_PY = '''"""Geohash encoding."""

from __future__ import annotations

_BASE32 = "0123456789bcdefghjkmnpqrstuvwxyz"


def encode(lat: float, lon: float, precision: int = 9) -> str:
    """Geohash of a point, `precision` characters long."""
    lat_rng, lon_rng = [-90.0, 90.0], [-180.0, 180.0]
    bits, bit, ch, even, out = [16, 8, 4, 2, 1], 0, 0, True, []
    while len(out) < precision:
        rng, val = (lon_rng, lon) if even else (lat_rng, lat)
        mid = (rng[0] + rng[1]) / 2
        if val > mid:
            ch |= bits[bit]
            rng[0] = mid
        else:
            rng[1] = mid
        even = not even
        if bit < 4:
            bit += 1
        else:
            out.append(_BASE32[ch])
            bit, ch = 0, 0
    return "".join(out)


def decode_bbox(geohash: str) -> dict[str, float]:
    """Bounding box of a geohash as {"south", "west", "north", "east"}."""
    lat_rng, lon_rng = [-90.0, 90.0], [-180.0, 180.0]
    even = True
    for c in geohash:
        cd = _BASE32.index(c)
        for mask in (16, 8, 4, 2, 1):
            rng = lon_rng if even else lat_rng
            mid = (rng[0] + rng[1]) / 2
            if cd & mask:
                rng[0] = mid
            else:
                rng[1] = mid
            even = not even
    return {"south": lat_rng[0], "west": lon_rng[0], "north": lat_rng[1], "east": lon_rng[1]}
'''

CLI_PY = '''"""Command line: `python -m geokit distance LAT1 LON1 LAT2 LON2 [--unit km|mi]`."""

from __future__ import annotations

import argparse

from geokit.distance import haversine_km
from geokit.units import km_to_miles


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="geokit")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("distance")
    for name in ("lat1", "lon1", "lat2", "lon2"):
        d.add_argument(name, type=float)
    d.add_argument("--unit", choices=["km", "mi"], default="km")
    args = p.parse_args(argv)
    km = haversine_km(args.lat1, args.lon1, args.lat2, args.lon2)
    print(f"{km_to_miles(km) if args.unit == 'mi' else round(km, 3)} {args.unit}")
    return 0
'''

README = """# geokit

Small geometry helpers: great-circle distances, bearings, unit conversions and geohashes.

## Install

    pip install geokit

## Command line

    python -m geokit distance 51.5 -0.12 48.85 2.35
    python -m geokit distance 51.5 -0.12 48.85 2.35 --units mi

The distance command prints kilometres unless you ask for miles.

## Quick start

    from geokit.distance import haversine_km
    haversine_km(51.5, -0.12, 48.85, 2.35)   # about 343.5
"""

USAGE = """# Usage guide

## Distances

`haversine_km(lat1, lon1, lat2, lon2)` returns the great-circle distance in kilometres. Inputs
are degrees.

`initial_bearing(lat1, lon1, lat2, lon2)` returns the bearing from the first point to the second,
in degrees clockwise from north.

## Nearby points

`within_radius(center, points)` returns the indexes of the points within 10 km of `center`.
Pass `radius_km` to change the radius.

## Units

`km_to_miles(km)` and `miles_to_km(miles)` round to 3 decimal places by default.
`feet_to_meters(feet)` converts feet to metres.
"""

API = """# API reference

## geokit.distance
- `haversine_km(lat1, lon1, lat2, lon2) -> float`: distance in km.
- `bearing_deg(lat1, lon1, lat2, lon2) -> float`: initial bearing in degrees, 0 to 360.
- `within_radius(center, points, radius_km=5.0) -> list[int]`: indexes of points within the radius.

## geokit.units
- `km_to_miles(km, precision=3) -> float`
- `miles_to_km(miles, precision=3) -> float`
- `feet_to_meters(feet) -> float`
- `meters_to_feet(meters) -> float`

## geokit.geohash
- `encode(lat, lon, precision=9) -> str`
- `decode_bbox(geohash) -> tuple[float, float, float, float]`: (south, west, north, east).
"""

FILES = {"geokit/__init__.py": '"""geokit: small geometry helpers."""\n', "geokit/distance.py": DISTANCE_PY,
         "geokit/units.py": UNITS_PY, "geokit/geohash.py": GEOHASH_PY, "geokit/cli.py": CLI_PY,
         "geokit/__main__.py": "from geokit.cli import main\n\nraise SystemExit(main())\n",
         "README.md": README, "docs/usage.md": USAGE, "docs/api.md": API}

# (file, a phrase that identifies the stale statement)
STALE = [
    ("README.md", "--units mi"),                         # flag is --unit
    ("docs/usage.md", "initial_bearing"),                # renamed to bearing_deg
    ("docs/usage.md", "within 10 km"),                   # default radius is 5 km
    ("docs/api.md", "meters_to_feet"),                   # function does not exist
    ("docs/api.md", "tuple[float, float, float, float]"),  # decode_bbox returns a dict
]


def _api(root: Path) -> dict[str, list[str]]:
    out = {}
    for p in sorted((root / "geokit").glob("*.py")):
        tree = ast.parse(p.read_text())
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                a = node.args
                out[f"{p.stem}.{node.name}"] = [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs]
    return out


def _score_stale(a: Any, truth: list) -> dict[str, Any]:
    found = set()
    extra = 0
    for item in (a or {}).get("stale") or []:
        if not isinstance(item, dict):
            continue
        f, q = norm(item.get("file")), norm(item.get("quote"))
        hit = [i for i, (tf, key) in enumerate(truth) if f.endswith(tf.lower()) and key.lower() in q]
        if hit:
            found.update(hit)
        else:
            extra += 1
    tp = len(found)
    p = tp / (tp + extra) if tp + extra else (1.0 if not truth else 0.0)
    r = tp / len(truth)
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"quality": round(f1, 4), "precision": round(p, 4), "recall": round(r, 4),
            "missed": [truth[i][1] for i in range(len(truth)) if i not in found], "false_alarms": extra}


def _score_api(a: Any, truth: dict[str, list[str]]) -> dict[str, Any]:
    got = {}
    for item in (a or {}).get("functions") or []:
        if isinstance(item, dict) and item.get("name"):
            name = str(item["name"]).strip().replace("geokit.", "")
            got[name] = [str(x).split(":")[0].split("=")[0].strip() for x in item.get("params") or []]
    names = prf(set(got), set(truth))
    params_ok = sum(1 for k, v in truth.items() if got.get(k) == v)
    q = 0.5 * names["quality"] + 0.5 * (params_ok / len(truth))
    return {**names, "quality": round(q, 4), "params_correct": params_ok, "total": len(truth)}


def _local_stale(lm: Local) -> dict[str, Any]:
    stale = []
    schema = {"type": "object", "properties": {"stale": {"type": "array", "items": {"type": "object", "properties": {
        "quote": {"type": "string"}, "why": {"type": "string"}}, "required": ["quote", "why"]}}}, "required": ["stale"]}
    code = [lm.path(f) for f in ("geokit/distance.py", "geokit/units.py", "geokit/geohash.py", "geokit/cli.py")]
    for doc in ("README.md", "docs/usage.md", "docs/api.md"):
        res = lm.ask_json([lm.path(doc), *code],
                          f"The first file is documentation ({doc}); the others are the current code. Quote every "
                          "statement in the documentation that no longer matches the code (wrong names, defaults, "
                          "flags, return types, functions that do not exist). Quote the doc text exactly.",
                          schema, 500, "doc_drift")
        for item in (res or {}).get("stale") or []:
            stale.append({"file": doc, "quote": item.get("quote", "")})
    return {"stale": stale}


def _local_api(lm: Local) -> dict[str, Any]:
    out = []
    schema = {"type": "object", "properties": {"functions": {"type": "array", "items": {"type": "object", "properties": {
        "name": {"type": "string"}, "params": {"type": "array", "items": {"type": "string"}}},
        "required": ["name", "params"]}}}, "required": ["functions"]}
    for mod in ("distance", "units", "geohash", "cli"):
        res = lm.ask_json([lm.path(f"geokit/{mod}.py")],
                          "List the public top-level functions (names not starting with _) with their parameter "
                          "names in order.", schema, 300, "api_inventory")
        for f in (res or {}).get("functions") or []:
            out.append({"name": f"{mod}.{str(f.get('name', '')).split('.')[-1]}", "params": f.get("params") or []})
    return {"functions": out}


class DocsSuite(Suite):
    name = "docs"
    workflow = "Docs and knowledge"
    persona = "technical writers, developers"
    description = "Find documentation that drifted from the code; inventory the public API."

    def build(self, dest: Path) -> dict[str, Any]:
        for rel, text in FILES.items():
            p = dest / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        return {"api": _api(dest)}

    def cases(self, ctx: dict[str, Any]) -> list[Case]:
        return [
            Case("stale-docs", "Which documentation statements are out of date?",
                 "README.md, docs/usage.md and docs/api.md document the geokit package. Find every statement in "
                 "them that no longer matches the code in geokit/ (names, defaults, flags, return types, functions "
                 "that do not exist). For each, give the doc file and quote the stale text exactly. Do not change "
                 "any files other than answer.json.",
                 {"type": "object", "properties": {"stale": {"type": "array", "items": {"type": "object", "properties": {
                     "file": {"type": "string"}, "quote": {"type": "string"}}, "required": ["file", "quote"]}}},
                  "required": ["stale"], "additionalProperties": False},
                 STALE, _score_stale, _local_stale,
                 ideal=lambda t: {"stale": [{"file": f, "quote": k} for f, k in t]}),
            Case("api-inventory", "List the public API",
                 "List every public top-level function in the geokit package as `module.function` (module "
                 "without the geokit prefix, e.g. units.km_to_miles) with its parameter names in order. Do not "
                 "change any files other than answer.json.",
                 {"type": "object", "properties": {"functions": {"type": "array", "items": {"type": "object",
                  "properties": {"name": {"type": "string"}, "params": {"type": "array", "items": {"type": "string"}}},
                  "required": ["name", "params"]}}}, "required": ["functions"], "additionalProperties": False},
                 ctx["api"], _score_api, _local_api,
                 ideal=lambda t: {"functions": [{"name": k, "params": list(v)} for k, v in t.items()]}),
        ]


SUITE = DocsSuite()
