"""Workflow evals: one suite per real-world way teams use AI agents and LLMs.

    python -m bench.workflows list
    python -m bench.workflows run --suite review --arm local --endpoint local-5060
    python -m bench.workflows run --suite spec_driven --case spec-drift --arm cloud --cloud claude-haiku-5-5
    python -m bench.workflows report bench/results/<run>
"""

from __future__ import annotations

from bench.workflows.core import Suite
from bench.workflows.suites import docs, explore, ops, private_data, product, review, spec_driven

SUITES: dict[str, Suite] = {s.SUITE.name: s.SUITE for s in (spec_driven, explore, product, review, docs, ops,
                                                              private_data)}
