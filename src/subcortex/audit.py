"""Checked rule and claim auditing: the `ask` output mode `{"audit": ...}`.

Two forms:
  1. Rule / requirement audit:
         {"audit": {"rules": "<file>" | {id: definition} | [id]}}
     Checks the target files in `refs` against EVERY rule one by one (evidence first: expected,
     observed, optional quote, then violated boolean), so absence rules (missing header, missing
     tests, unimplemented behavior) are never skipped. Every rule flagged `violated: true` is then
     re-checked in an independent second reading against the rule definition and target evidence,
     dropping false alarms before returning `{"violated": [...], "details": [...], "checks": {...}}`.

  2. Document / claim audit:
         {"audit": {"claims_from": "<doc file>"}}
     Audits every factual code claim in `<doc file>` (names, flags, defaults, parameters, return
     types, behaviors) against the other files in `refs`, verifies each flagged quote against
     `<doc file>` verbatim, and confirms flagged claims in an independent second reading, returning
     `{"findings": [{"file": ..., "quote": ..., "code_fact": ...}], "checks": {...}}`.
"""

from __future__ import annotations

import concurrent.futures
import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from subcortex.citations import _LINE_PREFIX_RE
from subcortex.models import BackendError, ContextOverflowError, SubcortexError

if TYPE_CHECKING:
    from subcortex.service import SubcortexService

MAX_RULES = 40
RULE_BATCH_SIZE = 10
EACH_FILE_MAX_WORKERS = 1

_BULLET_RULE_RE = re.compile(
    r"^\s*[-*+]\s+(?P<mark>\*\*|`)?(?P<id>[A-Za-z0-9][\w.\-]{0,40})"
    r"(?P<title>\s+[^:*`\n]{1,80})?(?P=mark)?\s*[:\u2013\u2014]\s*(?P<body>\S.*)$"
)
_HEADING_RULE_RE = re.compile(
    r"^(?P<hashes>#{2,6})\s+(?:(?:Requirement|Rule|Check)\s*:\s*)?"
    r"(?P<mark>\*\*|`)?(?P<id>[A-Za-z0-9][\w.\-]{0,40})(?P=mark)?[:.]?(?:\s+(?P<title>.*))?$"
)


def _invalid(message: str) -> SubcortexError:
    return SubcortexError(message, error_type="invalid_argument")


@dataclass
class Spec:
    rules: list[str]
    descriptions: dict[str, str]
    rules_file: str | None = None
    claims_from: str | None = None
    each_file: str | None = None


def parse_spec(output: dict[str, Any]) -> Spec:
    a = output.get("audit")
    if not isinstance(a, dict):
        raise _invalid(
            '`output.audit` must be {"rules": ...}, {"claims_from": "<doc file>"}, or {"each_file": "<check>"}.'
        )
    has_rules = "rules" in a and a.get("rules") is not None
    has_claims = "claims_from" in a and a.get("claims_from") is not None
    has_each = "each_file" in a and a.get("each_file") is not None
    if sum(bool(x) for x in (has_rules, has_claims, has_each)) != 1:
        raise _invalid('`output.audit` takes exactly one of "rules", "claims_from", or "each_file".')
    if has_each:
        raw_each = a.get("each_file")
        if raw_each is True:
            return Spec([], {}, each_file="")
        if not isinstance(raw_each, str) or not raw_each.strip():
            raise _invalid('`output.audit.each_file` must be a non-empty check description or `true`.')
        return Spec([], {}, each_file=raw_each.strip())
    if has_claims:
        src = a.get("claims_from")
        if not isinstance(src, str) or not src.strip():
            raise _invalid('`output.audit.claims_from` must name the document file whose claims to audit.')
        return Spec([], {}, claims_from=src.strip())
    raw = a.get("rules")
    if isinstance(raw, str) and raw.strip():
        return Spec([], {}, rules_file=raw.strip())
    if isinstance(raw, dict):
        rules = [str(k).strip() for k in raw]
        descs = {str(k).strip(): str(v).strip() for k, v in raw.items() if str(v).strip()}
    elif isinstance(raw, list):
        rules = [str(x).strip() for x in raw]
        descs = {}
    else:
        raise _invalid('`output.audit.rules` must be a file path, list of rule ids, or {id: definition} object.')
    check_rules(rules)
    return Spec(rules, descs)


def check_rules(rules: list[str]) -> None:
    if not 1 <= len(set(rules)) == len(rules) <= MAX_RULES or any(not r.strip() for r in rules):
        raise _invalid(f"Give 1 to {MAX_RULES} distinct, non-empty rule ids.")


def _looks_like_id(token: str, marked: bool) -> bool:
    return bool(marked or re.search(r"[\d_\-]", token))


def rules_from_text(text: str) -> dict[str, str]:
    """Extract {rule_id: definition} from a checklist or spec markdown file.

    Supports:
      - Bullet rules: `- **SEC-001 Hard-coded credentials**: description...` or `- `rule`: desc`
        (including indented continuation lines)
      - Heading rules: `### Requirement: TASKS-001 Title` or `## RB-01 Title`
        (including body text and lower-level sub-headings such as `#### Scenario:`)
    """
    bullets: dict[str, list[str]] = {}
    cur_bullet: str | None = None
    for line in text.splitlines():
        m = _BULLET_RULE_RE.match(line)
        if m and _looks_like_id(m.group("id"), bool(m.group("mark"))):
            rid = m.group("id").strip()
            title = (m.group("title") or "").strip()
            body = m.group("body").strip()
            lead = f"{title}: {body}" if title else body
            bullets[rid] = [lead]
            cur_bullet = rid
        elif cur_bullet is not None and line.startswith(("  ", "\t")) and line.strip():
            bullets[cur_bullet].append(line.strip())
        else:
            cur_bullet = None
    by_bullet = {k: " ".join(v).strip() for k, v in bullets.items()}

    headings: dict[str, list[str]] = {}
    cur_head: str | None = None
    cur_level = 0
    for line in text.splitlines():
        m = _HEADING_RULE_RE.match(line)
        if m and _looks_like_id(m.group("id"), bool(m.group("mark"))):
            level = len(m.group("hashes"))
            rid = m.group("id").strip()
            title = (m.group("title") or "").strip()
            headings[rid] = [title] if title else []
            cur_head = rid
            cur_level = level
        elif line.lstrip().startswith("#"):
            hashes = len(line.lstrip()) - len(line.lstrip().lstrip("#"))
            if cur_head is not None and hashes > cur_level:
                headings[cur_head].append(line.strip())
            else:
                cur_head = None
                cur_level = 0
        elif cur_head is not None and line.strip():
            headings[cur_head].append(line.strip())
    by_heading = {k: " ".join(v).strip() for k, v in headings.items()}

    return max((by_bullet, by_heading), key=len)


def _norm(s: str) -> str:
    return " ".join(str(s or "").split())


def _clean_quote(quote: str) -> str:
    return _LINE_PREFIX_RE.sub("", str(quote or "").strip()).strip()


def _quote_in_text(quote: str, text: str) -> bool:
    q = _norm(_clean_quote(quote)).strip("`")
    if len(q) < 3:
        return False
    return q in _norm(text)


# ----------------------------------------------------------------------------------- rule audit


def _rule_schema(rule_ids: list[str]) -> dict[str, Any]:
    props = {
        rid: {
            "type": "object",
            "properties": {
                "expected": {"type": "string"},
                "observed": {"type": "string"},
                "quote": {"type": "string"},
                "violated": {"type": "boolean"},
            },
            "required": ["expected", "observed", "quote", "violated"],
        }
        for rid in rule_ids
    }
    return {"type": "object", "properties": {"checks": {
        "type": "object", "properties": props, "required": rule_ids, "additionalProperties": False,
    }}, "required": ["checks"]}


def _rule_prompt(instruction: str, spec: Spec, rule_ids: list[str]) -> str:
    defs = "\n".join(
        f"- {r}" + (f": {spec.descriptions[r]}" if r in spec.descriptions else "")
        for r in rule_ids
    )
    return (
        f"{instruction}\n\n"
        "Check EVERY rule below against the files above, one by one:\n"
        f"{defs}\n\n"
        "For each rule id, return (keep `expected` and `observed` to one concise sentence each):\n"
        "- `expected`: the exact numbers, conditions, headers, files or behaviors the rule requires\n"
        "- `observed`: what the target file(s) actually do (or explicitly note what is absent)\n"
        "- `quote`: the offending line copied verbatim from the target file if violated (or \"\" for absence rules / passing rules)\n"
        "- `violated`: true ONLY if the target file(s) clearly break this exact rule; false if satisfied.\n\n"
        'Return JSON only: {"checks": {<rule_id>: {"expected": ..., "observed": ..., "quote": ..., "violated": ...}}}.'
    )


def _verify_rules_schema(rule_ids: list[str]) -> dict[str, Any]:
    props = {
        rid: {
            "type": "object",
            "properties": {"reason": {"type": "string"}, "confirmed": {"type": "boolean"}},
            "required": ["reason", "confirmed"],
        }
        for rid in rule_ids
    }
    return {"type": "object", "properties": {"verdicts": {
        "type": "object", "properties": props, "required": rule_ids, "additionalProperties": False,
    }}, "required": ["verdicts"]}


def _verify_rules_prompt(spec: Spec, flagged: list[dict[str, Any]]) -> str:
    items = []
    for f in flagged:
        rid = f["id"]
        defn = spec.descriptions.get(rid, "")
        quote_part = f"\n  quoted line: {json.dumps(f['quote'])}" if f.get("quote") else ""
        items.append(
            f"- {rid}" + (f" ({defn})" if defn else "") + "\n"
            f"  claimed expected: {f['expected']}\n"
            f"  claimed observed: {f['observed']}{quote_part}"
        )
    return (
        "You are an independent skeptical reviewer verifying flagged violations against the files above.\n"
        "Re-check ONLY these flagged rules carefully against the exact rule wording and the actual file text:\n"
        + "\n".join(items)
        + "\n\nConfirm a violation (`confirmed: true`) ONLY if the file genuinely breaks the rule's actual "
        "requirement — reject false alarms (e.g., a log message merely mentioning the word 'password' is NOT "
        "a hard-coded credential unless a literal secret value is hard-coded; a requirement is NOT violated if "
        "the code actually implements its exact limit, status code, header, or behavior).\n"
        'Return JSON only: {"verdicts": {<rule_id>: {"reason": ..., "confirmed": true|false}}}.'
    )


def run_rules(
    service: "SubcortexService",
    spec: Spec,
    target_refs: list[Any],
    target_text: str,
    instruction: str,
    key: str,
    task_class: str | None,
    model: str | None,
) -> dict[str, Any]:
    raws: list[dict[str, Any]] = []
    first_row: list[int] = []
    checks_map: dict[str, dict[str, Any]] = {}

    for n in range(0, len(spec.rules), RULE_BATCH_SIZE):
        batch = spec.rules[n:n + RULE_BATCH_SIZE]
        raw = service.delegate(
            instruction=_rule_prompt(instruction, spec, batch),
            file_paths=target_refs,
            output_format=_rule_schema(batch),
            task_tag=task_class,
            model=model,
            max_tokens=max(1200, 160 + 220 * len(batch)),
            call_key=f"{key}:b{n // RULE_BATCH_SIZE}",
        )
        raws.append(raw)
        if not first_row and getattr(service, "last_call_id", None) is not None:
            first_row.append(service.last_call_id)
        try:
            data = json.loads(raw.get("response") or "")
            got = data.get("checks") if isinstance(data, dict) else None
            if isinstance(got, dict):
                for rid in batch:
                    if isinstance(got.get(rid), dict):
                        checks_map[rid] = got[rid]
        except ValueError:
            pass

    flagged: list[dict[str, Any]] = []
    quotes_verified = 0
    for rid in spec.rules:
        item = checks_map.get(rid) or {}
        if item.get("violated") is True:
            quote = str(item.get("quote") or "").strip()
            q_ok = _quote_in_text(quote, target_text) if quote else False
            if q_ok:
                quotes_verified += 1
            flagged.append({
                "id": rid,
                "expected": str(item.get("expected") or "").strip(),
                "observed": str(item.get("observed") or "").strip(),
                "quote": quote,
                "quote_verified": q_ok,
            })

    confirmed: list[dict[str, Any]] = []
    rejected = 0
    if flagged:
        fids = [f["id"] for f in flagged]
        verdicts: dict[str, Any] = {}
        try:
            raw_v = service.delegate(
                instruction=_verify_rules_prompt(spec, flagged),
                file_paths=target_refs,
                output_format=_verify_rules_schema(fids),
                task_tag=task_class,
                model=model,
                max_tokens=80 + 90 * len(fids),
                call_key=f"{key}:verify",
            )
            raws.append(raw_v)
            vdata = json.loads(raw_v.get("response") or "")
            if isinstance(vdata, dict) and isinstance(vdata.get("verdicts"), dict):
                verdicts = vdata["verdicts"]
        except (ValueError, ContextOverflowError, BackendError):
            verdicts = {}
        for f in flagged:
            v = verdicts.get(f["id"])
            if isinstance(v, dict) and v.get("confirmed") is False:
                rejected += 1
            else:
                f["confirmed"] = True
                if isinstance(v, dict) and v.get("reason"):
                    f["verify_reason"] = str(v["reason"]).strip()
                confirmed.append(f)

    counts = {
        "rules": len(spec.rules),
        "flagged": len(flagged),
        "confirmed": len(confirmed),
        "rejected_by_second_reading": rejected,
        "quotes_verified": quotes_verified,
    }
    if first_row and hasattr(service, "telemetry"):
        service.telemetry.set_call_checks(first_row[0], counts)
    return {
        "result": {"violated": [c["id"] for c in confirmed], "details": confirmed},
        "checks": counts,
        "raws": raws,
    }


# ---------------------------------------------------------------------------------- claim audit


def _claims_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "claims": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "doc_quote": {"type": "string"},
                        "code_fact": {"type": "string"},
                        "violated": {"type": "boolean"},
                    },
                    "required": ["doc_quote", "code_fact", "violated"],
                },
            }
        },
        "required": ["claims"],
    }


def _claims_prompt(instruction: str, doc_label: str) -> str:
    return (
        f"{instruction}\n\n"
        f"Audit EVERY factual claim in `{doc_label}` (every function/class name, CLI command or flag spelling, "
        "default parameter value, parameter list, return type, and stated behavior) against the other files above.\n"
        "List each claim in `claims` with:\n"
        "- `doc_quote`: exact text copied character for character from the document\n"
        "- `code_fact`: exact matching definition/flag/default/return type in the code (or 'not found in code')\n"
        "- `violated`: true if the document differs in ANY detail (even a single letter like `--units` vs `--unit`, "
        "a wrong default value, a renamed/removed function, or a different return type); false if it matches.\n\n"
        'Return JSON only: {"claims": [{"doc_quote": ..., "code_fact": ..., "violated": true|false}]}.'
    )


def _verify_claims_schema(n: int) -> dict[str, Any]:
    keys = [f"c{i}" for i in range(n)]
    props = {
        k: {
            "type": "object",
            "properties": {"reason": {"type": "string"}, "confirmed": {"type": "boolean"}},
            "required": ["reason", "confirmed"],
        }
        for k in keys
    }
    return {"type": "object", "properties": {"verdicts": {
        "type": "object", "properties": props, "required": keys, "additionalProperties": False,
    }}, "required": ["verdicts"]}


def _verify_claims_prompt(doc_label: str, flagged: list[dict[str, Any]]) -> str:
    lines = [
        f"- c{i}: doc says {json.dumps(f['quote'])} | claimed code fact: {f['code_fact']}"
        for i, f in enumerate(flagged)
    ]
    return (
        f"Verify each flagged mismatch in `{doc_label}` against the code files above:\n"
        + "\n".join(lines)
        + "\n\nSet `confirmed: true` if the documented function/symbol does NOT exist in the code files, OR if "
        "its name, CLI flag spelling, default value, parameter list, or return type differs in any detail from "
        "the code. Set `confirmed: false` ONLY if the doc quote actually matches the code completely.\n"
        'Return JSON only: {"verdicts": {"c0": {"reason": ..., "confirmed": true|false}, ...}}.'
    )


def run_claims(
    service: "SubcortexService",
    doc_label: str,
    doc_text: str,
    all_refs: list[Any],
    instruction: str,
    key: str,
    task_class: str | None,
    model: str | None,
) -> dict[str, Any]:
    raws: list[dict[str, Any]] = []
    raw = service.delegate(
        instruction=_claims_prompt(instruction, doc_label),
        file_paths=all_refs,
        output_format=_claims_schema(),
        task_tag=task_class,
        model=model,
        max_tokens=1600,
        call_key=f"{key}:claims",
    )
    raws.append(raw)
    first_row = getattr(service, "last_call_id", None)

    claims: list[dict[str, Any]] = []
    try:
        data = json.loads(raw.get("response") or "")
        if isinstance(data, dict) and isinstance(data.get("claims"), list):
            claims = [c for c in data["claims"] if isinstance(c, dict)]
    except ValueError:
        claims = []

    flagged: list[dict[str, Any]] = []
    quotes_verified = 0
    for c in claims:
        if c.get("violated") is not True:
            continue
        quote = _clean_quote(c.get("doc_quote") or "")
        q_ok = _quote_in_text(quote, doc_text) if quote else False
        if q_ok:
            quotes_verified += 1
        elif quote:
            # Drop hallucinated quotes that do not appear in the document
            continue
        flagged.append({
            "file": doc_label,
            "quote": quote,
            "code_fact": str(c.get("code_fact") or "").strip(),
            "quote_verified": q_ok,
        })

    confirmed: list[dict[str, Any]] = []
    rejected = 0
    if flagged:
        verdicts: dict[str, Any] = {}
        try:
            raw_v = service.delegate(
                instruction=_verify_claims_prompt(doc_label, flagged),
                file_paths=all_refs,
                output_format=_verify_claims_schema(len(flagged)),
                task_tag=task_class,
                model=model,
                max_tokens=80 + 90 * len(flagged),
                call_key=f"{key}:verify",
            )
            raws.append(raw_v)
            vdata = json.loads(raw_v.get("response") or "")
            if isinstance(vdata, dict) and isinstance(vdata.get("verdicts"), dict):
                verdicts = vdata["verdicts"]
        except (ValueError, ContextOverflowError, BackendError):
            verdicts = {}
        for i, f in enumerate(flagged):
            v = verdicts.get(f"c{i}")
            if isinstance(v, dict) and v.get("confirmed") is False:
                rejected += 1
            else:
                f["confirmed"] = True
                if isinstance(v, dict) and v.get("reason"):
                    f["verify_reason"] = str(v["reason"]).strip()
                confirmed.append(f)

    counts = {
        "claims": len(claims),
        "flagged": len(flagged),
        "confirmed": len(confirmed),
        "rejected_by_second_reading": rejected,
        "quotes_verified": quotes_verified,
    }
    if first_row is not None and hasattr(service, "telemetry"):
        service.telemetry.set_call_checks(first_row, counts)
    return {
        "result": {"findings": confirmed},
        "checks": counts,
        "raws": raws,
    }


# ---------------------------------------------------------------------------------- per-file audit


def _single_file_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "code_checks": {
                "type": "array",
                "items": {"type": "string"},
                "maxItems": 5,
            },
            "violated": {"type": "boolean"},
            "quote": {"type": "string"},
            "issue": {"type": "string"},
        },
        "required": ["code_checks", "violated", "quote", "issue"],
    }


def _single_file_prompt(check: str, instruction: str, label: str) -> str:
    criterion = f"{check}\n{instruction}".strip() if check and check != instruction else (check or instruction)
    return (
        f"Audit requirement for `{label}`:\n{criterion}\n\n"
        "If this file is an empty or docstring-only package marker (such as `__init__.py` with no "
        "implementation logic), return `violated: false` immediately.\n\n"
        "Otherwise, in `code_checks` (3-5 short bullets, max 15 words each), inspect the ACTUAL executable "
        "expressions in helper functions and methods one by one against the requirement / file docstring:\n"
        "- Check for any constant, exclusion, cap, or parameter defined in the docstring/module but ignored in code.\n"
        "- Check every comparison operator (`>` vs `>=`, `<` vs `<=`, `==` vs `!=`) on a boundary input.\n"
        "- Check every formula, divisor, rounding rule, date window, set membership, or cap on a concrete value.\n"
        "Then set `violated: true` ONLY if an executable expression contradicts the requirement; copy the "
        "exact faulty code line verbatim into `quote` and state the concrete mismatch in `issue` "
        "(else `violated: false`, empty `quote` and `issue`).\n"
        'Return JSON only: {"code_checks": [...], "violated": true|false, "quote": "...", "issue": "..."}.'
    )


def _verify_file_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "reason": {"type": "string"},
            "quote": {"type": "string"},
            "fix_hint": {"type": "string"},
            "confirmed": {"type": "boolean"},
        },
        "required": ["reason", "quote", "fix_hint", "confirmed"],
    }


def _verify_file_prompt(check: str, instruction: str, finding: dict[str, Any]) -> str:
    criterion = f"{check}\n{instruction}".strip() if check and check != instruction else (check or instruction)
    return (
        f"Audit requirement:\n{criterion}\n\n"
        f"A first pass flagged a possible defect in `{finding['file']}`:\n"
        f"- Issue: {finding['issue']}\n"
        f"- Quoted line: {json.dumps(finding['quote'])}\n\n"
        "Re-read the entire file above carefully, testing boundary inputs and concrete example numbers.\n"
        "- Set `confirmed: true` ONLY if the code genuinely contradicts the requirement. Give the exact verbatim "
        "faulty code line in `quote` and a concrete 1-sentence `fix_hint`.\n"
        "- Set `confirmed: false` if the code actually obeys the requirement or the first pass misread it.\n"
        'Return JSON only: {"reason": ..., "quote": ..., "fix_hint": ..., "confirmed": true|false}.'
    )


def _is_docstring_only_init(chunk: Any) -> bool:
    name = chunk.display_path.rsplit("/", 1)[-1]
    if name != "__init__.py":
        return False
    code_lines = [
        ln.strip() for ln in chunk.content.splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    joined = "\n".join(code_lines)
    if not joined:
        return True
    try:
        import ast
        tree = ast.parse(chunk.content)
        return all(
            isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
            for node in tree.body
        )
    except SyntaxError:
        return False


def run_each_file(
    service: "SubcortexService",
    check: str,
    chunks: list[Any],
    instruction: str,
    key: str,
    task_class: str | None,
    model: str | None,
) -> dict[str, Any]:
    """Audit each file in `chunks` individually with expression-level checks, then verify flagged files."""
    auditable = [ch for ch in chunks if not _is_docstring_only_init(ch)]
    raws: list[dict[str, Any]] = []
    first_row: list[int] = []

    def _audit_one(idx_ch: tuple[int, Any]) -> tuple[int, Any, dict[str, Any] | None, dict[str, Any]]:
        idx, ch = idx_ch
        raw: dict[str, Any] | None = None
        for attempt in range(2):
            try:
                raw = service.delegate(
                    instruction=_single_file_prompt(check, instruction, ch.display_path),
                    file_paths=[str(ch.resolved_path)],
                    output_format=_single_file_schema(),
                    task_tag=task_class or "review",
                    model=model,
                    max_tokens=360,
                    call_key=f"{key}:f{idx}" if attempt == 0 else f"{key}:f{idx}r{attempt}",
                )
                break
            except BackendError:
                if attempt == 1:
                    return idx, ch, None, {}
        try:
            data = json.loads((raw or {}).get("response") or "{}")
            parsed = data if isinstance(data, dict) else {}
        except ValueError:
            parsed = {}
        return idx, ch, raw, parsed

    workers = max(1, min(EACH_FILE_MAX_WORKERS, len(auditable)))
    if workers > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_audit_one, enumerate(auditable)))
    else:
        results = [_audit_one(item) for item in enumerate(auditable)]
    results.sort(key=lambda r: r[0])

    flagged: list[dict[str, Any]] = []
    failed_files: list[str] = []
    chunk_by_label = {ch.display_path: ch for ch in auditable}
    for _idx, ch, raw, parsed in results:
        if raw is None:
            failed_files.append(ch.display_path)
            continue
        raws.append(raw)
        if not first_row and getattr(service, "last_call_id", None) is not None:
            first_row.append(service.last_call_id)
        if parsed.get("violated") is not True:
            continue
        quote = _clean_quote(parsed.get("quote") or "")
        flagged.append({
            "file": ch.display_path,
            "issue": str(parsed.get("issue") or "").strip(),
            "checks": parsed.get("code_checks") or [],
            "quote": quote,
            "quote_verified": _quote_in_text(quote, ch.content) if quote else False,
        })

    confirmed: list[dict[str, Any]] = []
    rejected = 0
    quotes_verified = 0
    for i, f in enumerate(flagged):
        ch = chunk_by_label[f["file"]]
        v: dict[str, Any] = {}
        try:
            raw_v = service.delegate(
                instruction=_verify_file_prompt(check, instruction, f),
                file_paths=[str(ch.resolved_path)],
                output_format=_verify_file_schema(),
                task_tag=task_class or "review",
                model=model,
                max_tokens=400,
                call_key=f"{key}:fv{i}",
            )
            raws.append(raw_v)
            vdata = json.loads(raw_v.get("response") or "")
            if isinstance(vdata, dict):
                v = vdata
        except (ValueError, ContextOverflowError, BackendError):
            v = {}
        if v.get("confirmed") is False:
            rejected += 1
            continue
        v_quote = _clean_quote(v.get("quote") or "") or f["quote"]
        q_ok = _quote_in_text(v_quote, ch.content) if v_quote else False
        if q_ok:
            quotes_verified += 1
        entry: dict[str, Any] = {
            "file": f["file"],
            "issue": f["issue"],
            "quote": v_quote,
            "quote_verified": q_ok,
            "confirmed": True,
        }
        if v.get("fix_hint"):
            entry["fix_hint"] = str(v["fix_hint"]).strip()
        if v.get("reason"):
            entry["verify_reason"] = str(v["reason"]).strip()
        confirmed.append(entry)

    counts = {
        "files_audited": len(auditable) - len(failed_files),
        "failed_files": len(failed_files),
        "flagged": len(flagged),
        "confirmed": len(confirmed),
        "rejected_by_second_reading": rejected,
        "quotes_verified": quotes_verified,
    }
    if first_row and hasattr(service, "telemetry"):
        service.telemetry.set_call_checks(first_row[0], counts)
    res_obj: dict[str, Any] = {
        "findings": confirmed,
        "files_audited": len(auditable) - len(failed_files),
        "clean_files": len(auditable) - len(failed_files) - len(confirmed),
    }
    if failed_files:
        res_obj["failed_files"] = failed_files
    return {
        "result": res_obj,
        "checks": counts,
        "raws": raws,
    }
