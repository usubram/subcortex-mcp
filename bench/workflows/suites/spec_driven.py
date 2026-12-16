"""Spec-driven development (OpenSpec layout): drift, traceability, change progress.

Fixture: a small task-tracking service (`taskapp/`) with capability specs under
`openspec/specs/<capability>/spec.md` (requirement ids, SHALL statements, scenarios) and an
in-flight change under `openspec/changes/add-due-dates/` (proposal, tasks, spec delta).
Four requirements are violated by the code; the change is partly implemented.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from bench.workflows.core import Case, Local, Suite, label_accuracy, prf

TASKS_PY = '''"""Task store and operations."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone

from taskapp.errors import Conflict, NotFound, ValidationError

MAX_TITLE = 120
MAX_TAGS = 5


@dataclass
class Task:
    id: int
    owner: str
    title: str
    tags: list[str] = field(default_factory=list)
    done: bool = False
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: datetime | None = None
    due_date: date | None = None


class TaskStore:
    def __init__(self) -> None:
        self._tasks: dict[int, Task] = {}
        self._next = 1

    def create(self, owner: str, title: str, tags: list[str] | None = None, due_date: date | None = None) -> Task:
        title = validate_title(title)
        tags = validate_tags(tags or [])
        if due_date is not None and due_date < date.today():
            raise ValidationError("due_date must not be in the past")
        task = Task(id=self._next, owner=owner, title=title, tags=tags, due_date=due_date)
        self._tasks[task.id] = task
        self._next += 1
        return task

    def get(self, owner: str, task_id: int) -> Task:
        task = self._tasks.get(task_id)
        if task is None or task.owner != owner:
            raise NotFound(f"task {task_id}")
        return task

    def complete(self, owner: str, task_id: int) -> Task:
        task = self.get(owner, task_id)
        if task.done:
            return task
        task.done = True
        task.completed_at = datetime.now(timezone.utc)
        return task

    def reopen(self, owner: str, task_id: int) -> Task:
        task = self.get(owner, task_id)
        if not task.done:
            raise Conflict(f"task {task_id} is not completed")
        task.done = False
        task.completed_at = None
        return task

    def delete(self, owner: str, task_id: int) -> None:
        self.get(owner, task_id)
        del self._tasks[task_id]

    def list(self, owner: str, done: bool | None = None) -> list[Task]:
        tasks = [t for t in self._tasks.values() if t.owner == owner]
        if done is not None:
            tasks = [t for t in tasks if t.done == done]
        return sorted(tasks, key=lambda t: t.created_at)


def validate_title(title: str) -> str:
    if not title or len(title) > MAX_TITLE:
        raise ValidationError(f"title must be 1-{MAX_TITLE} characters")
    return title


def validate_tags(tags: list[str]) -> list[str]:
    if len(tags) > MAX_TAGS:
        raise ValidationError(f"at most {MAX_TAGS} tags")
    cleaned = []
    for tag in tags:
        tag = tag.strip().lower()
        if not tag.isidentifier():
            raise ValidationError(f"invalid tag {tag!r}")
        if tag not in cleaned:
            cleaned.append(tag)
    return cleaned
'''

AUTH_PY = '''"""Bearer-token authentication."""

from __future__ import annotations

import hashlib
import hmac
import time

from taskapp.errors import Unauthorized

TOKEN_TTL_SECONDS = 36000
SECRET = b"dev-only-secret"


def issue_token(user: str, now: float | None = None) -> str:
    issued = int(now if now is not None else time.time())
    sig = hmac.new(SECRET, f"{user}:{issued}".encode(), hashlib.sha256).hexdigest()
    return f"{user}:{issued}:{sig}"


def authenticate(header: str | None, now: float | None = None) -> str:
    if not header or not header.startswith("Bearer "):
        raise Unauthorized("missing bearer token")
    try:
        user, issued, sig = header[len("Bearer "):].split(":")
    except ValueError:
        raise Unauthorized("malformed token") from None
    expected = hmac.new(SECRET, f"{user}:{issued}".encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        raise Unauthorized("bad signature")
    if (now if now is not None else time.time()) - int(issued) > TOKEN_TTL_SECONDS:
        raise Unauthorized("token expired")
    return user
'''

PAGINATION_PY = '''"""Cursor pagination for list endpoints."""

from __future__ import annotations

import base64
import json

from taskapp.errors import ValidationError

DEFAULT_PAGE_SIZE = 20
MAX_PAGE_SIZE = 1000


def page_size(requested: int | None) -> int:
    if requested is None:
        return DEFAULT_PAGE_SIZE
    if requested < 1:
        raise ValidationError("limit must be positive")
    return min(requested, MAX_PAGE_SIZE)


def encode_cursor(offset: int) -> str:
    return base64.urlsafe_b64encode(json.dumps({"o": offset}).encode()).decode()


def decode_cursor(cursor: str | None) -> int:
    if not cursor:
        return 0
    try:
        return int(json.loads(base64.urlsafe_b64decode(cursor.encode()))["o"])
    except (ValueError, KeyError):
        raise ValidationError("bad cursor") from None


def paginate(items: list, limit: int | None, cursor: str | None) -> tuple[list, str | None]:
    size = page_size(limit)
    start = decode_cursor(cursor)
    page = items[start:start + size]
    nxt = encode_cursor(start + size) if start + size < len(items) else None
    return page, nxt
'''

RATELIMIT_PY = '''"""Per-user fixed-window rate limiting."""

from __future__ import annotations

import time

from taskapp.errors import TooManyRequests

WINDOW_SECONDS = 60
LIMIT_PER_WINDOW = 120


class RateLimiter:
    def __init__(self) -> None:
        self._windows: dict[str, tuple[int, int]] = {}

    def check(self, user: str, now: float | None = None) -> int:
        """Count one request; return the remaining budget or raise TooManyRequests."""
        t = int(now if now is not None else time.time())
        window = t - t % WINDOW_SECONDS
        start, count = self._windows.get(user, (window, 0))
        if start != window:
            start, count = window, 0
        if count >= LIMIT_PER_WINDOW:
            raise TooManyRequests(retry_after=start + WINDOW_SECONDS - t)
        self._windows[user] = (start, count + 1)
        return LIMIT_PER_WINDOW - count - 1
'''

ERRORS_PY = '''"""API errors with their HTTP status."""


class ApiError(Exception):
    status = 500


class ValidationError(ApiError):
    status = 422


class Unauthorized(ApiError):
    status = 401


class NotFound(ApiError):
    status = 404


class Conflict(ApiError):
    status = 409


class TooManyRequests(ApiError):
    status = 429

    def __init__(self, retry_after: int) -> None:
        super().__init__(f"retry after {retry_after}s")
        self.retry_after = retry_after
'''

API_PY = '''"""Request handlers: authenticate, rate limit, call the store, shape the response."""

from __future__ import annotations

from datetime import date

from taskapp.auth import authenticate
from taskapp.errors import ApiError
from taskapp.pagination import paginate
from taskapp.ratelimit import RateLimiter
from taskapp.tasks import TaskStore

STORE = TaskStore()
LIMITER = RateLimiter()


def _serialize(task) -> dict:
    return {"id": task.id, "title": task.title, "tags": task.tags, "done": task.done,
            "created_at": task.created_at.isoformat(),
            "completed_at": task.completed_at.isoformat() if task.completed_at else None,
            "due_date": task.due_date.isoformat() if task.due_date else None}


def handle(method: str, path: str, headers: dict, body: dict | None = None, query: dict | None = None) -> tuple[int, dict]:
    try:
        user = authenticate(headers.get("Authorization"))
        LIMITER.check(user)
        query = query or {}
        if method == "POST" and path == "/tasks":
            due = date.fromisoformat(body["due_date"]) if body and body.get("due_date") else None
            task = STORE.create(user, body.get("title", ""), body.get("tags"), due)
            return 201, _serialize(task)
        if method == "GET" and path == "/tasks":
            done = {"true": True, "false": False}.get(query.get("done"))
            page, nxt = paginate(STORE.list(user, done), int(query["limit"]) if "limit" in query else None,
                                 query.get("cursor"))
            return 200, {"items": [_serialize(t) for t in page], "next_cursor": nxt}
        if path.startswith("/tasks/"):
            parts = path.split("/")
            task_id = int(parts[2])
            if method == "POST" and len(parts) == 4 and parts[3] == "complete":
                return 200, _serialize(STORE.complete(user, task_id))
            if method == "POST" and len(parts) == 4 and parts[3] == "reopen":
                return 200, _serialize(STORE.reopen(user, task_id))
            if method == "DELETE" and len(parts) == 3:
                STORE.delete(user, task_id)
                return 204, {}
            if method == "GET" and len(parts) == 3:
                return 200, _serialize(STORE.get(user, task_id))
        return 404, {"error": "no such route"}
    except ApiError as exc:
        body = {"error": str(exc)}
        if hasattr(exc, "retry_after"):
            body["retry_after"] = exc.retry_after
        return exc.status, body
'''

SPEC_TASKS = """# Tasks capability

## Purpose
Users create, list, complete, reopen and delete their own tasks.

## Requirements

### Requirement: TASKS-001 Title length
The system SHALL accept task titles of 1 to 120 characters and reject others with 422.

#### Scenario: Title too long
- **WHEN** a user creates a task with a 121-character title
- **THEN** the response is 422

### Requirement: TASKS-002 Title whitespace
The system SHALL trim leading and trailing whitespace from titles before validating and storing them.

#### Scenario: Padded title
- **WHEN** a user creates a task titled "  buy milk  "
- **THEN** the stored title is "buy milk"

### Requirement: TASKS-003 Ownership
The system SHALL only let users read, complete, reopen or delete their own tasks; other users' tasks
SHALL respond 404 as if they did not exist.

#### Scenario: Someone else's task
- **WHEN** user B requests user A's task
- **THEN** the response is 404

### Requirement: TASKS-004 Completing twice
The system SHALL reject completing a task that is already completed with 409.

#### Scenario: Double complete
- **WHEN** a user completes the same task twice
- **THEN** the second request responds 409

### Requirement: TASKS-005 Reopen
The system SHALL let users reopen a completed task, clearing its completion time, and SHALL reject
reopening a task that is not completed with 409.

### Requirement: TASKS-006 Tags
The system SHALL accept at most 5 tags per task, store them lower-cased and without duplicates, and
reject tags that are not identifiers with 422.

### Requirement: TASKS-007 Listing order
The system SHALL list tasks oldest first by creation time, optionally filtered by `done`.
"""

SPEC_AUTH = """# Auth capability

## Requirements

### Requirement: AUTH-001 Bearer tokens
The system SHALL require an `Authorization: Bearer <token>` header on every request and respond 401
when it is missing, malformed or has a bad signature.

### Requirement: AUTH-002 Token lifetime
Tokens SHALL expire 3600 seconds (one hour) after they are issued; expired tokens respond 401.

#### Scenario: Expired token
- **WHEN** a token issued 3601 seconds ago is used
- **THEN** the response is 401
"""

SPEC_PAGINATION = """# Pagination capability

## Requirements

### Requirement: PAGE-001 Default page size
List endpoints SHALL return 20 items when no `limit` is given.

### Requirement: PAGE-002 Maximum page size
List endpoints SHALL cap `limit` at 100 items; larger values are treated as 100.

### Requirement: PAGE-003 Cursors
List endpoints SHALL return an opaque `next_cursor` while more items remain and `null` on the last
page, and SHALL respond 422 to a cursor they cannot decode.
"""

SPEC_RATELIMIT = """# Rate limiting capability

## Requirements

### Requirement: RATE-001 Per-user limit
The system SHALL allow each user 120 requests per 60-second window and respond 429 beyond that.

### Requirement: RATE-002 Retry-After
A 429 response SHALL tell the client how many seconds remain until the window resets.

### Requirement: RATE-003 Limit before work
The system SHALL count a request against the limit only after the user is authenticated.
"""

PROPOSAL = """# Change: add-due-dates

## Why
Users plan work by deadline. Tasks need an optional due date, and users want to see what is overdue.

## What Changes
- Tasks gain an optional `due_date` (ISO date).
- Creating a task with a due date in the past is rejected.
- `GET /tasks?overdue=true` lists open tasks whose due date has passed.
- `GET /tasks?sort=due` orders by due date, tasks without one last.

## Impact
- Affected specs: tasks
- Affected code: taskapp/tasks.py, taskapp/api.py
"""

CHANGE_TASKS = """# Tasks: add-due-dates

## 1. Implementation
- [ ] 1.1 Add an optional `due_date` field to `Task` and serialize it in API responses
- [ ] 1.2 Reject creating a task whose `due_date` is in the past (422)
- [ ] 1.3 Support `GET /tasks?overdue=true` (open tasks with `due_date` before today)
- [ ] 1.4 Support `GET /tasks?sort=due` (due date ascending, tasks without one last)

## 2. Tests
- [ ] 2.1 Unit tests for due-date validation
- [ ] 2.2 Unit tests for overdue filtering and due sorting
"""

DELTA = """# Delta for tasks

## ADDED Requirements

### Requirement: TASKS-101 Due dates
The system SHALL accept an optional ISO `due_date` on task creation, return it on every task, and
reject a `due_date` before today with 422.

### Requirement: TASKS-102 Overdue filter
`GET /tasks?overdue=true` SHALL return only open tasks whose `due_date` is before today.

### Requirement: TASKS-103 Due sorting
`GET /tasks?sort=due` SHALL order tasks by `due_date` ascending, with tasks that have none last.
"""

TEST_TASKS = '''import unittest
from datetime import date, timedelta

from taskapp.errors import ValidationError
from taskapp.tasks import TaskStore


class DueDateTests(unittest.TestCase):
    def test_past_due_date_rejected(self):
        with self.assertRaises(ValidationError):
            TaskStore().create("a", "t", due_date=date.today() - timedelta(days=1))

    def test_future_due_date_kept(self):
        t = TaskStore().create("a", "t", due_date=date.today() + timedelta(days=3))
        self.assertIsNotNone(t.due_date)


if __name__ == "__main__":
    unittest.main()
'''

REQUIREMENTS = ["TASKS-001", "TASKS-002", "TASKS-003", "TASKS-004", "TASKS-005", "TASKS-006", "TASKS-007",
                "AUTH-001", "AUTH-002", "PAGE-001", "PAGE-002", "PAGE-003", "RATE-001", "RATE-002", "RATE-003"]
VIOLATED = ["TASKS-002", "TASKS-004", "AUTH-002", "PAGE-002"]
TRACE = {  # requirement -> function that implements (or should implement) it
    "TASKS-001": "validate_title", "TASKS-002": "validate_title", "TASKS-003": "get", "TASKS-004": "complete",
    "TASKS-005": "reopen", "TASKS-006": "validate_tags", "TASKS-007": "list",
    "AUTH-001": "authenticate", "AUTH-002": "authenticate",
    "PAGE-001": "page_size", "PAGE-002": "page_size", "PAGE-003": "paginate",
    "RATE-001": "check", "RATE-002": "check", "RATE-003": "handle",
}
CHANGE_DONE = {"1.1": "done", "1.2": "done", "1.3": "not_done", "1.4": "not_done", "2.1": "done", "2.2": "not_done"}

FILES = {
    "taskapp/__init__.py": '"""Task tracking API."""\n',
    "taskapp/errors.py": ERRORS_PY, "taskapp/tasks.py": TASKS_PY, "taskapp/auth.py": AUTH_PY,
    "taskapp/pagination.py": PAGINATION_PY, "taskapp/ratelimit.py": RATELIMIT_PY, "taskapp/api.py": API_PY,
    "tests/__init__.py": "", "tests/test_due_dates.py": TEST_TASKS,
    "openspec/project.md": "# Project\n\nTask tracking API. Specs are the source of truth; code must follow them.\n",
    "openspec/specs/tasks/spec.md": SPEC_TASKS, "openspec/specs/auth/spec.md": SPEC_AUTH,
    "openspec/specs/pagination/spec.md": SPEC_PAGINATION, "openspec/specs/ratelimit/spec.md": SPEC_RATELIMIT,
    "openspec/changes/add-due-dates/proposal.md": PROPOSAL, "openspec/changes/add-due-dates/tasks.md": CHANGE_TASKS,
    "openspec/changes/add-due-dates/specs/tasks/spec.md": DELTA,
}

CODE = ["taskapp/tasks.py", "taskapp/auth.py", "taskapp/pagination.py", "taskapp/ratelimit.py", "taskapp/api.py"]
SPECS = {"tasks": "openspec/specs/tasks/spec.md", "auth": "openspec/specs/auth/spec.md",
         "pagination": "openspec/specs/pagination/spec.md", "ratelimit": "openspec/specs/ratelimit/spec.md"}
SPEC_CODE = {"tasks": ["taskapp/tasks.py"], "auth": ["taskapp/auth.py"], "pagination": ["taskapp/pagination.py"],
             "ratelimit": ["taskapp/ratelimit.py", "taskapp/api.py"]}


def _ids(xs: Any) -> set[str]:
    return {str(x).strip().upper() for x in (xs or []) if str(x).strip()}


def _local_drift(lm: Local) -> dict[str, Any]:
    violated: set[str] = set()
    schema = {"type": "object", "properties": {"violated": {"type": "array", "items": {"type": "string"}}},
              "required": ["violated"]}
    for cap, spec in SPECS.items():
        res = lm.ask_json([lm.path(spec), *map(lm.path, SPEC_CODE[cap])],
                          "The first file is a spec with requirement ids (e.g. TASKS-001). The other files are the "
                          "code. List the ids of requirements the code does NOT satisfy. Check each number and "
                          "behaviour exactly. Ids only.", schema, 300, "spec_drift")
        violated |= _ids((res or {}).get("violated"))
    return {"violated": sorted(violated)}


def _local_trace(lm: Local) -> dict[str, Any]:
    trace: dict[str, str] = {}
    schema = {"type": "object", "properties": {"trace": {"type": "object", "additionalProperties": {"type": "string"}}},
              "required": ["trace"]}
    for cap, spec in SPECS.items():
        res = lm.ask_json([lm.path(spec), *map(lm.path, SPEC_CODE[cap])],
                          "For each requirement id in the spec (first file), name the one function in the code files "
                          "that implements it. Answer {\"trace\": {\"<id>\": \"<function name>\"}}.", schema, 400,
                          "spec_trace")
        for k, v in ((res or {}).get("trace") or {}).items():
            trace[str(k).upper()] = str(v).split("(")[0].split(".")[-1].strip()
    return {"trace": trace}


def _local_progress(lm: Local) -> dict[str, Any]:
    schema = {"type": "object", "properties": {"status": {"type": "object", "additionalProperties": {
        "type": "string", "enum": ["done", "not_done"]}}}, "required": ["status"]}
    res = lm.ask_json([lm.path("openspec/changes/add-due-dates/tasks.md"), lm.path("taskapp/tasks.py"),
                       lm.path("taskapp/api.py"), lm.path("tests/test_due_dates.py")],
                      "The first file is a change's task list. Using the code and tests that follow, decide for each "
                      "task number (1.1, 1.2, ...) whether it is implemented: \"done\" or \"not_done\".", schema, 300,
                      "spec_progress")
    return {"status": (res or {}).get("status") or {}}


class SpecDrivenSuite(Suite):
    name = "spec_driven"
    workflow = "Spec-driven development (OpenSpec)"
    persona = "developers, tech leads"
    description = "Keep code, specs and change task lists consistent."

    def build(self, dest: Path) -> dict[str, Any]:
        for rel, text in FILES.items():
            p = dest / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        return {}

    def cases(self, ctx: dict[str, Any]) -> list[Case]:
        return [
            Case("spec-drift", "Which spec requirements does the code violate?",
                 "This repo keeps OpenSpec capability specs under openspec/specs/ (requirement ids such as "
                 "TASKS-001) and the implementation under taskapp/. Find every requirement in openspec/specs/ that "
                 "the current code does not satisfy. Do not change any files other than answer.json.",
                 {"type": "object", "properties": {"violated": {"type": "array", "items": {"type": "string"}}},
                  "required": ["violated"], "additionalProperties": False},
                 VIOLATED, lambda a, t: prf(_ids((a or {}).get("violated")), set(t)), _local_drift,
                 ideal=lambda t: {"violated": list(t)}),
            Case("trace-matrix", "Which function implements each requirement?",
                 "Build a traceability matrix: for every requirement id in openspec/specs/, name the one function "
                 "in taskapp/ that implements it (function name only, no module or class). Do not change any files "
                 "other than answer.json.",
                 {"type": "object", "properties": {"trace": {"type": "object",
                                                             "additionalProperties": {"type": "string"}}},
                  "required": ["trace"], "additionalProperties": False},
                 TRACE, lambda a, t: label_accuracy({str(k).upper(): str(v).split("(")[0].split(".")[-1].strip()
                                                     for k, v in ((a or {}).get("trace") or {}).items()}, t),
                 _local_trace, ideal=lambda t: {"trace": dict(t)}),
            Case("change-progress", "Which tasks of the in-flight change are done?",
                 "The change openspec/changes/add-due-dates/ has a task list (tasks.md). Check the code and tests "
                 "and decide, for every task number, whether it is implemented. Do not change any files other "
                 "than answer.json.",
                 {"type": "object", "properties": {"status": {"type": "object", "additionalProperties": {
                     "type": "string", "enum": ["done", "not_done"]}}}, "required": ["status"],
                  "additionalProperties": False},
                 CHANGE_DONE, lambda a, t: label_accuracy((a or {}).get("status") or {}, t), _local_progress,
                 ideal=lambda t: {"status": dict(t)}),
        ]


SUITE = SpecDrivenSuite()
