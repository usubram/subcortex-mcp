"""Randomized session holdout: the causal check on every per-call estimate.

A fixed share of client sessions runs with delegation switched off. Comparing fully loaded cost
per outcome between the two arms measures what delegation actually changed, including effects the
per-call ledger cannot see (context hygiene, rework, quota).

The arm is a pure function of the client session id, so the MCP server (which refuses delegation
in holdout sessions) and the report (which compares arms) always agree without storing anything.
Tool definitions are identical in both arms, so the client's prompt cache is unaffected.
"""

from __future__ import annotations

import hashlib

HOLDOUT = "holdout"
TREATMENT = "treatment"
UNLINKED = "unlinked"
_SALT = "subcortex-holdout-v1"


def arm_for(client_session_id: str | None, rate: float) -> str:
    """'holdout' for a stable `rate` share of sessions, else 'treatment'.

    Sessions with no known client session id cannot be assigned and are 'unlinked'; they never
    enter the comparison.
    """
    if not client_session_id:
        return UNLINKED
    if rate <= 0.0:
        return TREATMENT
    digest = hashlib.sha256(f"{_SALT}:{client_session_id}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return HOLDOUT if bucket < min(rate, 1.0) else TREATMENT
