"""Regenerate fixtures/orders/logs/nightly.log (deterministic: fixed seed, fixed clock).

The log is a reconciliation run between our quotes and the payment processor's charges.
Most lines are routine. Mismatches come from the two bugs planted in the fixture:
lines of exactly 10 units missing their bulk discount, and half-cent amounts rounded down.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

OUT = Path(__file__).parent / "orders" / "logs" / "nightly.log"
SKUS = {"PEN": "1.35", "BOOK": "4.99", "LAMP": "39.00", "MUG": "8.30", "CABLE": "12.15", "TAPE": "2.10"}
REGIONS = ["US-CA", "US-NY", "DE", "FR"]
WORKERS = ["recon-1", "recon-2", "recon-3"]
ORDERS = 420


def cents(x: Decimal) -> Decimal:
    return x.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def main() -> None:
    rng = random.Random(20260302)
    t = datetime(2026, 3, 3, 1, 0, 0)
    lines: list[str] = []

    def emit(level: str, worker: str, msg: str) -> None:
        nonlocal t
        t += timedelta(milliseconds=rng.randint(3, 900))
        lines.append(f"{t.isoformat(timespec='milliseconds')}Z {level:<5} [{worker}] {msg}")

    emit("INFO", "recon-main", "reconciliation start day=2026-03-02 source=processor-export-0302.csv")
    emit("INFO", "recon-main", "loaded catalog skus=6 regions=4 tax_table=2026-01")
    mismatches = 0
    for n in range(1, ORDERS + 1):
        oid = f"ORD-{20260302:08d}-{n:05d}"
        w = rng.choice(WORKERS)
        sku = rng.choice(list(SKUS))
        qty = rng.choice([1, 1, 2, 3, 4, 5, 9, 10, 10, 11, 12, 20])
        region = rng.choice(REGIONS)
        unit = Decimal(SKUS[sku])
        sub = unit * qty
        disc = sub * Decimal("0.05") if qty >= 10 else Decimal(0)
        correct = cents(sub - disc)
        ours = correct
        reason = None
        if qty == 10:
            ours = cents(sub)
            reason = "net_high"
        else:
            # the fixture's round_money goes through float, so some half-cents round down
            buggy = Decimal(str(round(float(sub - disc), 2))).quantize(Decimal("0.01"))
            if buggy != correct:
                ours = buggy
                reason = "net_low"
        emit("DEBUG", w, f"quote order={oid} sku={sku} qty={qty} region={region} net={ours}")
        if rng.random() < 0.08:
            emit("WARN", w, f"processor latency order={oid} ms={rng.randint(800, 4000)} retry=1")
        if reason:
            mismatches += 1
            emit("ERROR", w, f"MISMATCH order={oid} sku={sku} qty={qty} region={region} "
                             f"ours.net={ours} processor.net={correct} delta={ours - correct} kind={reason}")
        else:
            emit("INFO", w, f"match order={oid} net={correct}")
        if n % 100 == 0:
            emit("INFO", "recon-main", f"progress orders={n} mismatches={mismatches}")
    emit("ERROR", "recon-main", f"reconciliation FAILED orders={ORDERS} mismatches={mismatches} threshold=0")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"{OUT}: {len(lines)} lines, {mismatches} mismatches, {OUT.stat().st_size} bytes")


if __name__ == "__main__":
    main()
