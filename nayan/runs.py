"""nayan.runs -- what an agent actually sent, and what came back.

One *run* is a session of related model calls: an agent working on a task. Each
call records the request, the response, and the routing decision that chose the
model, so a developer can read the whole execution instead of guessing.

Privacy is part of the design, not a setting bolted on later:

* an API key is never written to disk -- the registry stores the *name* of the
  environment variable, and headers are redacted before anything is saved;
* ``capture_bodies`` can be turned off, and then only shapes and sizes are kept;
* runs expire (``retention_days``), and any run can be deleted by id.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

RUNS_DIR = Path(os.environ.get("NAYAN_HOME", "~/.nayan")).expanduser() / "runs"

#: header names whose values are never persisted
SECRET_HEADERS = {
    "authorization",
    "api-key",
    "x-api-key",
    "openai-api-key",
    "cookie",
    "set-cookie",
    "proxy-authorization",
}

_lock = threading.Lock()


def _redact(headers: dict[str, str]) -> dict[str, str]:
    return {k: ("<redacted>" if k.lower() in SECRET_HEADERS else v) for k, v in headers.items()}


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16]


#: the vocabulary of an execution. Anything not in here is not an event.
EVENT_TYPES = (
    "run_started",
    "model_request",
    "routing_decision",
    "model_response",
    "tool_requested",
    "tool_result",
    "tool_executed",
    "tool_observed",
    "tool_failed",
    "tool_unconfirmed",
    "fallback_used",
    "run_completed",
    "run_failed",
    "investigation",
    "replay",
)

#: who reported the event. "observed" means nayan saw it happen; "reported"
#: means an integration told us about something nayan cannot see.
SOURCES = ("observed", "reported")


@dataclass
class Event:
    """One thing that happened during a run, in order.

    A model *requesting* a tool is an observation. The tool *running* is not
    something the gateway can see -- it happens in the agent. Those are separate
    event types with separate sources, so the timeline never implies nayan
    executed a tool it only saw requested.
    """

    id: str
    run_id: str
    at: float
    type: str
    source: str = "observed"
    call_id: str | None = None
    parent_id: str | None = None
    model: str | None = None
    tool: str | None = None
    duration_ms: float | None = None
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def __post_init__(self) -> None:
        if self.type not in EVENT_TYPES:
            raise ValueError(f"unknown event type {self.type!r}")
        if self.source not in SOURCES:
            raise ValueError(f"unknown event source {self.source!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Call:
    """One request/response pair through the gateway."""

    id: str
    at: float
    requested_model: str | None
    task: str | None
    decision: dict[str, Any]
    request: dict[str, Any]
    response: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    error: str | None = None
    streamed: bool = False
    fallback_used: str | None = None
    #: the alias that actually produced the response -- differs from the routing
    #: decision when a fallback served it
    served_by: str | None = None
    headers: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["headers"] = _redact(self.headers)
        return d


@dataclass
class Run:
    id: str
    created_at: float
    app: str = ""
    title: str = ""
    calls: list[Call] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)

    @property
    def updated_at(self) -> float:
        stamps = [c.at for c in self.calls] + [e.at for e in self.events]
        return max(stamps, default=self.created_at)

    def tool_states(self) -> list[dict[str, Any]]:
        """What became of each tool the model asked for.

        Three facts, and they are not interchangeable:

        * **requested** -- the model asked. Seen in the response; proves nothing more.
        * **executed** -- the tool ran. Reported by the executor (``tool_executed``,
          or the older ``tool_result``), with a status and a result digest.
        * **observed** -- the model was told a result. Seen as a ``role: tool``
          message in the *next* request. The harness wrote that message, so it may
          be truncated, summarised or wrong.

        A gateway only sees requested and observed. That is the whole reason
        ``observed`` is a separate state: the model having been told something is
        not evidence the tool did it.
        """
        out: list[dict[str, Any]] = []
        for e in self.events:
            if e.type != "tool_requested":
                continue
            calls = (e.data or {}).get("calls") or []
            if not calls:
                calls = [{"function": {"name": e.tool or "?"}}]
            for c in calls:
                cid = c.get("id")
                name = (c.get("function") or {}).get("name") or e.tool or "?"

                def matches(x, _cid=cid, _name=name, _call=e.call_id):
                    if x.call_id and _call and x.call_id != _call:
                        return False
                    if _cid and (x.data or {}).get("tool_call_id") == _cid:
                        return True
                    return x.tool == _name

                executed = any(
                    x.type in ("tool_executed", "tool_result") and matches(x) for x in self.events
                )
                failed = any(x.type == "tool_failed" and matches(x) for x in self.events)
                observed = any(x.type == "tool_observed" and matches(x) for x in self.events)
                state = (
                    "executed"
                    if executed
                    else "failed"
                    if failed
                    else "observed"
                    if observed
                    else "unconfirmed"
                )
                out.append(
                    {
                        "call_id": e.call_id,
                        "tool_call_id": cid,
                        "tool": name,
                        "state": state,
                        "executed": executed,
                        "observed": observed,
                        "failed": failed,
                    }
                )
        return out

    @staticmethod
    def _on_fallback(c: Call) -> bool:
        """True when this call was served by a model routing did not choose."""
        chosen = (c.decision or {}).get("model")
        served = c.served_by or c.fallback_used
        return bool(c.fallback_used) or (
            served is not None and chosen is not None and served != chosen
        )

    def fallback_window(self) -> dict[str, Any] | None:
        """How long the agent ran on a model routing did not choose.

        A silent fallback is the dangerous kind: the run looks fine and the
        answer came from a different model than the rule asked for. The span
        runs from the first fallback call to the end of the run, or to the last
        fallback call if the run later recovered.
        """
        fb = [c for c in self.calls if self._on_fallback(c)]
        if not fb:
            return None
        first = min(c.at for c in fb)
        last_fb = max(c.at for c in fb)
        last_call = max(self.calls, key=lambda c: c.at) if self.calls else None
        still = bool(last_call and self._on_fallback(last_call))
        end = self.updated_at if still else last_fb
        return {
            "calls": len(fb),
            "of": len(self.calls),
            "first_at": first,
            "last_at": last_fb,
            "seconds": round(max(0.0, end - first), 1),
            "still_on_fallback": still,
            "models": sorted(
                {(c.served_by or c.fallback_used) for c in fb if (c.served_by or c.fallback_used)}
            ),
            "intended": sorted(
                {(c.decision or {}).get("model") for c in fb if (c.decision or {}).get("model")}
            ),
        }

    @property
    def finished(self) -> bool:
        return any(e.type in ("run_completed", "run_failed") for e in self.events)

    def summary(self) -> dict[str, Any]:
        errors = sum(1 for c in self.calls if c.error)
        states = self.tool_states()
        return {
            "id": self.id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "app": self.app,
            "title": self.title,
            "calls": len(self.calls),
            "errors": errors,
            "models": sorted({c.decision.get("model", "?") for c in self.calls}),
            "tools": sum(len(c.response.get("tool_calls") or []) for c in self.calls),
            "tools_requested": len(states),
            "tools_confirmed": sum(1 for x in states if x["executed"]),
            "tools_observed": sum(1 for x in states if x["observed"]),
            "tools_failed": sum(1 for x in states if x["failed"]),
            "tools_unconfirmed": sum(1 for x in states if x["state"] == "unconfirmed"),
            "fallback_calls": (self.fallback_window() or {}).get("calls", 0),
            "fallback_seconds": (self.fallback_window() or {}).get("seconds", 0.0),
            "on_fallback": bool((self.fallback_window() or {}).get("still_on_fallback")),
            "fallback_models": (self.fallback_window() or {}).get("models", []),
            "fallback_intended": (self.fallback_window() or {}).get("intended", []),
            "finished": self.finished,
            "events": len(self.events),
            "tool_results": sum(
                1 for e in self.events if e.type == "tool_result" and e.source == "reported"
            ),
            "tokens": sum(
                int((c.response.get("usage") or {}).get("total_tokens") or 0) for c in self.calls
            ),
        }


class RunStore:
    def __init__(
        self, root: Path | None = None, capture_bodies: bool = True, retention_days: int = 7
    ) -> None:
        self.root = Path(root or RUNS_DIR)
        self.root.mkdir(parents=True, exist_ok=True)
        self.capture_bodies = capture_bodies
        self.retention_days = retention_days

    # -- paths --------------------------------------------------------------
    def _path(self, run_id: str) -> Path:
        safe = "".join(c for c in run_id if c.isalnum() or c in "-_")[:64]
        return self.root / f"{safe}.json"

    # -- writing ------------------------------------------------------------
    def record(self, run_id: str, call: Call, app: str = "", title: str = "") -> Run:
        with _lock:
            run = self.get(run_id) or Run(id=run_id, created_at=time.time(), app=app)
            if title and not run.title:
                run.title = title[:120]
            run.calls.append(self._shape(call))
            self._path(run_id).write_text(
                json.dumps(self._as_dict(run), indent=1), encoding="utf-8"
            )
            return run

    def _shape(self, call: Call) -> Call:
        """Apply the privacy policy before anything touches disk."""
        if not self.capture_bodies:
            req = call.request or {}
            msgs = req.get("messages") or []
            call.request = {
                "captured": False,
                "messages": len(msgs),
                "chars": sum(len(str(m.get("content", ""))) for m in msgs),
                "digest": _digest(json.dumps(msgs, sort_keys=True)),
                "params": {
                    k: v
                    for k, v in req.items()
                    if k in ("temperature", "top_p", "max_tokens", "stream", "tools")
                },
            }
            resp = call.response or {}
            text = resp.get("text", "")
            call.response = {
                "captured": False,
                "chars": len(text),
                "digest": _digest(text),
                "finish_reason": resp.get("finish_reason"),
                "usage": resp.get("usage"),
                "tool_calls": resp.get("tool_calls") or [],
            }
        return call

    @staticmethod
    def _as_dict(run: Run) -> dict[str, Any]:
        return {
            "id": run.id,
            "created_at": run.created_at,
            "app": run.app,
            "title": run.title,
            "calls": [c.to_dict() for c in run.calls],
            "events": [e.to_dict() for e in run.events],
        }

    # -- events -------------------------------------------------------------
    def record_event(self, event: Event) -> Run:
        """Append one event and persist. Ordering is by timestamp, not arrival."""
        with _lock:
            run = self.get(event.run_id) or Run(id=event.run_id, created_at=event.at)
            run.events.append(event)
            run.events.sort(key=lambda e: e.at)
            self._path(event.run_id).write_text(
                json.dumps(self._as_dict(run), indent=1), encoding="utf-8"
            )
            return run

    def timeline(self, run_id: str) -> list[dict[str, Any]]:
        """Events and calls merged into one chronological list."""
        run = self.get(run_id)
        if run is None:
            return []
        # same-millisecond events need a stable reading order: what started the
        # call, then the call itself, then what came back
        order = {
            "run_started": 0,
            "routing_decision": 1,
            "model_request": 2,
            "call": 3,
            "fallback_used": 4,
            "model_response": 5,
            "tool_requested": 6,
            "tool_result": 7,
            "investigation": 8,
            "replay": 9,
            "run_completed": 10,
            "run_failed": 10,
        }
        items: list[dict[str, Any]] = [dict(e.to_dict(), kind="event") for e in run.events]
        items += [dict(c.to_dict(), kind="call") for c in run.calls]
        items.sort(key=lambda x: (x.get("at", 0), order.get(x.get("type") or x.get("kind"), 99)))
        return items

    # -- reading ------------------------------------------------------------
    def get(self, run_id: str) -> Run | None:
        p = self._path(run_id)
        if not p.is_file():
            return None
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        calls = [Call(**c) for c in raw.get("calls", [])]
        # older run files have no events; they stay readable
        events = []
        for e in raw.get("events", []):
            try:
                events.append(Event(**e))
            except (TypeError, ValueError):
                continue
        return Run(
            id=raw.get("id", run_id),
            created_at=raw.get("created_at", 0),
            app=raw.get("app", ""),
            title=raw.get("title", ""),
            calls=calls,
            events=events,
        )

    def list(self, limit: int = 50) -> list[dict[str, Any]]:
        out = []
        for p in self.root.glob("*.json"):
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                calls = [Call(**c) for c in raw.get("calls", [])]
                # events too: the summary counts tool states from them, and
                # without this the run list reported zero events and zero tools
                events = []
                for e in raw.get("events", []):
                    try:
                        events.append(Event(**e))
                    except (TypeError, ValueError):
                        continue
                out.append(
                    Run(
                        id=raw.get("id", p.stem),
                        created_at=raw.get("created_at", 0),
                        app=raw.get("app", ""),
                        title=raw.get("title", ""),
                        calls=calls,
                        events=events,
                    ).summary()
                )
            except (OSError, ValueError, TypeError):
                continue
        out.sort(key=lambda r: r["updated_at"], reverse=True)
        return out[:limit]

    def delete(self, run_id: str) -> bool:
        p = self._path(run_id)
        if p.is_file():
            p.unlink()
            return True
        return False

    def purge_expired(self, now: float | None = None) -> int:
        if self.retention_days <= 0:
            return 0
        cutoff = (now or time.time()) - self.retention_days * 86400
        removed = 0
        for p in self.root.glob("*.json"):
            try:
                if p.stat().st_mtime < cutoff:
                    p.unlink()
                    removed += 1
            except OSError:
                continue
        return removed


def new_run_id() -> str:
    return "run_" + uuid.uuid4().hex[:12]


def new_call_id() -> str:
    return "call_" + uuid.uuid4().hex[:10]


def new_event_id() -> str:
    return "ev_" + uuid.uuid4().hex[:10]
