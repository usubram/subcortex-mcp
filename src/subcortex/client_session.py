"""Link a stdio MCP server to the client session it serves, and handle client hooks.

Nothing in the MCP protocol tells a stdio server which client session it serves, so ledger
rows could not be joined to the client's own telemetry. Claude Code solves that from the
outside: its SessionStart hook receives the `session_id` on stdin. `subcortex hook
session-start` records it under the client's process id, and the server, a descendant of
the same client process, looks the newest one up on every tool call. That also survives
`/clear` and `/resume`, which change the session id without restarting MCP servers.

Resolution order:
1. hook: newest SessionStart row for our client pid, written after that process started;
2. env: `CLAUDE_CODE_SESSION_ID`, if the client passes it to the server's environment;
3. neither: the call is recorded unlinked, and the ledger reports linkage coverage.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, TextIO

_MAX_HOOK_INPUT_BYTES = 1024 * 1024
_MAX_ANCESTOR_DEPTH = 16
_CLIENT_PROCESS_NAMES = ("claude",)


def _proc_name_and_ppid(pid: int) -> tuple[str | None, int | None]:
    """Process name and parent pid, from /proc on Linux or `ps` elsewhere."""
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        try:
            raw = stat_path.read_text(encoding="utf-8", errors="replace")
            # Format: "pid (comm) state ppid ..."; comm may itself contain spaces or parens.
            lpar, rpar = raw.index("("), raw.rindex(")")
            name = raw[lpar + 1 : rpar]
            fields = raw[rpar + 2 :].split()
            return name, int(fields[1])
        except (OSError, ValueError, IndexError):
            return None, None
    try:
        out = subprocess.run(
            ["ps", "-o", "ppid=,comm=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        ).stdout.strip()
        ppid_raw, _, comm = out.partition(" ")
        return os.path.basename(comm.strip()) or None, int(ppid_raw)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None, None


def process_start_epoch(pid: int) -> float | None:
    """Wall-clock start time of a process, or None if unavailable."""
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        try:
            raw = stat_path.read_text(encoding="utf-8", errors="replace")
            fields = raw[raw.rindex(")") + 2 :].split()
            start_ticks = int(fields[19])  # field 22 overall; 20th after "(comm)"
            btime = None
            for line in Path("/proc/stat").read_text().splitlines():
                if line.startswith("btime "):
                    btime = int(line.split()[1])
                    break
            if btime is None:
                return None
            return btime + start_ticks / float(os.sysconf("SC_CLK_TCK"))
        except (OSError, ValueError, IndexError):
            return None
    try:
        out = subprocess.run(
            ["ps", "-o", "lstart=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        ).stdout.strip()
        return time.mktime(time.strptime(out, "%a %b %d %H:%M:%S %Y")) if out else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def find_client_pid(env: Mapping[str, str] | None = None, *, start_pid: int | None = None) -> int | None:
    """Process id of the MCP client (Claude Code) this process descends from."""
    env = env if env is not None else os.environ
    raw = (env.get("CLAUDE_PID") or "").strip()
    if raw.isdigit() and _pid_alive(int(raw)):
        return int(raw)
    pid = start_pid if start_pid is not None else os.getppid()
    for _ in range(_MAX_ANCESTOR_DEPTH):
        if pid is None or pid <= 1:
            return None
        name, ppid = _proc_name_and_ppid(pid)
        if name and any(n in name.lower() for n in _CLIENT_PROCESS_NAMES):
            return pid
        pid = ppid
    return None


class ClientSessionLink:
    """Resolves the client session id for this server process; the client pid is cached."""

    def __init__(self, env: Mapping[str, str] | None = None) -> None:
        self._env = env if env is not None else os.environ
        self._pid_resolved = False
        self._client_pid: int | None = None
        self._client_started_at: float | None = None

    def _ensure_pid(self) -> None:
        if self._pid_resolved:
            return
        self._pid_resolved = True
        self._client_pid = find_client_pid(self._env)
        if self._client_pid is not None:
            self._client_started_at = process_start_epoch(self._client_pid)

    def resolve(self, telemetry: Any) -> tuple[str | None, str | None]:
        self._ensure_pid()
        if self._client_pid is not None:
            # A row written before this client process started belongs to an earlier
            # process that had the same pid; ignore it.
            not_before = (self._client_started_at - 1.0) if self._client_started_at else None
            sid = telemetry.latest_client_session_for_pid(self._client_pid, not_before=not_before)
            if sid:
                return sid, "hook"
        env_sid = (self._env.get("CLAUDE_CODE_SESSION_ID") or "").strip()
        if env_sid:
            return env_sid, "env"
        return None, None


# -- Hook handlers -----------------------------------------------------------------------


def _read_hook_input(stream: TextIO) -> dict[str, Any]:
    raw = stream.read(_MAX_HOOK_INPUT_BYTES)
    data = json.loads(raw) if raw.strip() else {}
    return data if isinstance(data, dict) else {}


def handle_session_start(data: dict[str, Any], telemetry: Any, env: Mapping[str, str] | None = None) -> bool:
    """Record a SessionStart hook event. Returns False if the input has no session id."""
    sid = str(data.get("session_id") or "").strip()
    if not sid:
        return False
    telemetry.record_client_session(
        client_session_id=sid[:200],
        client_pid=find_client_pid(env),
        source=(str(data.get("source"))[:40] if data.get("source") else None),
        cwd=(str(data.get("cwd"))[:1000] if data.get("cwd") else None),
        transcript_path=(str(data.get("transcript_path"))[:1000] if data.get("transcript_path") else None),
    )
    return True


def handle_post_tool_use(data: dict[str, Any], telemetry: Any) -> bool:
    """Record a native file read by the cloud agent. Only the Read tool reads a whole file."""
    sid = str(data.get("session_id") or "").strip()
    tool_name = str(data.get("tool_name") or "")
    tool_input = data.get("tool_input") if isinstance(data.get("tool_input"), dict) else {}
    file_path = tool_input.get("file_path") if isinstance(tool_input, dict) else None
    if not sid or tool_name != "Read" or not isinstance(file_path, str) or not file_path.strip():
        return False
    path = file_path.strip()
    if not os.path.isabs(path):
        cwd = data.get("cwd")
        if isinstance(cwd, str) and cwd:
            path = os.path.join(cwd, path)
    telemetry.record_native_read(
        client_session_id=sid[:200],
        path=os.path.realpath(path),
        tool_name=tool_name,
    )
    return True


def run_hook(event: str, telemetry_factory: Any, *, stdin: TextIO | None = None) -> int:
    """Entry point for `subcortex hook <event>`.

    Always exits 0 and never writes to stdout: SessionStart stdout is added to the agent's
    context, and a failing hook must never disturb the session it measures.
    """
    try:
        data = _read_hook_input(stdin if stdin is not None else sys.stdin)
        telemetry = telemetry_factory()
        try:
            if event == "session-start":
                handle_session_start(data, telemetry)
            elif event == "post-tool-use":
                handle_post_tool_use(data, telemetry)
        finally:
            telemetry.close()
    except Exception as exc:  # pragma: no cover - defensive: hooks must not fail the client
        print(f"subcortex hook {event}: {exc}", file=sys.stderr)
    return 0


def hook_settings_snippet(command_prefix: str) -> dict[str, Any]:
    """Claude Code settings.json fragment that installs the hooks."""
    return {
        "hooks": {
            "SessionStart": [
                {"hooks": [{"type": "command", "command": f"{command_prefix} hook session-start"}]}
            ],
            "PostToolUse": [
                {
                    "matcher": "Read",
                    "hooks": [{"type": "command", "command": f"{command_prefix} hook post-tool-use"}],
                }
            ],
        }
    }
