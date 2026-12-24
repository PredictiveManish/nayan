"""nayan.investigate -- from a captured call to what happened inside.

A gateway call was served by *some* model somewhere. Two very different things
can follow, and they must never be confused:

**original**   the call was served by a model nayan runs itself, so the internals
               we can show are the internals of that very execution.

**reproduction** the call went to Ollama, vLLM or a cloud API. Those do not
               expose activations, so the only honest thing to do is replay the
               captured prompt against a model nayan *can* open, and label the
               result as a reproduction -- a different execution, on possibly a
               different model.

The stored record always carries which of the two it is, plus the differences
between the original request and the replay.
"""

import time
from typing import Any

from .runs import Event, RunStore, new_event_id

#: what a reproduction may change, and must therefore record
REPRO_FIELDS = ("model", "temperature", "top_p", "max_tokens", "seed", "backend")


def prompt_from(messages: list[dict[str, Any]]) -> str:
    """Flatten chat messages into the text a plain completion sees.

    Deliberately literal: system and user turns are kept, assistant turns are
    kept as context. No template is invented -- if the model has one, the
    backend applies it, and that difference is recorded.
    """
    parts: list[str] = []
    for m in messages:
        role = (m.get("role") or "user").strip()
        content = m.get("content")
        if isinstance(content, list):  # multimodal-style blocks
            content = " ".join(str(c.get("text", "")) for c in content if isinstance(c, dict))
        parts.append(f"{role}: {content or ''}".strip())
    return "\n".join(parts).strip()


def _emit(store: RunStore, run_id: str, kind: str, **fields: Any) -> None:
    try:
        store.record_event(
            Event(id=new_event_id(), run_id=run_id, at=time.time(), type=kind, **fields)
        )
    except Exception:  # noqa: BLE001
        pass


def investigate_call(
    store: RunStore,
    run_id: str,
    call_id: str,
    model_id: str,
    max_new_tokens: int = 32,
    save_trace=None,
) -> dict[str, Any]:
    """Run the captured prompt through a model nayan can open, and record it.

    This is **always a reproduction**. `backend.run()` performs a new inference;
    even with the same weights, the same parameters and the same prompt, it is a
    different execution from the one the gateway served. Nayan does not capture
    activations during a gateway call, so it cannot claim to show the internals
    of the original.

    `save_trace` is the server's persistence hook. If it is not given, or it
    fails, the returned record says the trace was not stored -- the caller must
    never be told a trace exists when it does not.
    """
    from .backends import BackendError, RunParams, open_backend

    run = store.get(run_id)
    if run is None:
        raise KeyError("no such run")
    call = next((c for c in run.calls if c.id == call_id), None)
    if call is None:
        raise KeyError("no such call")

    request = call.request or {}
    messages = request.get("messages") or []
    if not messages:
        raise ValueError(
            "this call stored no prompt body to investigate (capture_bodies may be off)"
        )

    prompt = prompt_from(messages)
    params = request.get("params") or {}

    original_model = call.decision.get("model")
    upstream_model = (call.request or {}).get("model_alias") or original_model
    # never "original": see the docstring. A matching model name proves nothing
    # about whether this is the same execution, and it is not.
    kind = "reproduction"

    try:
        backend = open_backend(model_id)
        trace = backend.run(
            model_id,
            prompt,
            RunParams(
                temperature=float(params.get("temperature") or 0),
                top_p=float(params.get("top_p") or 1.0),
                max_new_tokens=max_new_tokens,
            ),
        )
    except BackendError as exc:
        raise RuntimeError(str(exc)) from exc

    differences: dict[str, Any] = {
        "model": {"original": upstream_model, "reproduced": model_id},
        "note": "a new inference over the same prompt, not the internals of the original execution",
    }
    for field in REPRO_FIELDS:
        if field in params and field != "model":
            differences.setdefault(
                field,
                {"original": params.get(field), "reproduced": getattr(trace.params, field, None)},
            )

    # persist before reporting an id, so "open the trace" can never 404
    stored, storage_error = False, None
    if save_trace is not None:
        try:
            save_trace(trace.to_dict())
            stored = True
        except Exception as exc:  # noqa: BLE001
            storage_error = f"{type(exc).__name__}: {exc}"

    record = {
        "kind": kind,
        "call_id": call_id,
        "model_id": model_id,
        "prompt": prompt,
        "differences": differences,
        "trace_id": trace.id if stored else None,
        "trace_stored": stored,
        "storage_error": storage_error,
        "at": time.time(),
    }
    _emit(
        store,
        run_id,
        "investigation",
        call_id=call_id,
        model=model_id,
        data={
            "kind": kind,
            "trace_id": record["trace_id"],
            "trace_stored": stored,
            "differences": differences,
        },
    )

    return {"record": record, "trace": trace.to_dict()}


def replay_call(store: RunStore, run_id: str, call_id: str, registry) -> dict[str, Any]:
    """Send the captured request again and compare the two answers."""
    import httpx

    run = store.get(run_id)
    if run is None:
        raise KeyError("no such run")
    call = next((c for c in run.calls if c.id == call_id), None)
    if call is None:
        raise KeyError("no such call")

    alias = call.decision.get("model")
    entry = registry.get(alias) if alias else None
    if entry is None:
        raise ValueError(
            f"the model {alias!r} is no longer registered, so this call cannot be replayed"
        )

    request = call.request or {}
    if request.get("captured") is False or not request.get("messages"):
        raise ValueError("this call stored no prompt body to replay")

    body = {"model": entry.model, "messages": request["messages"]}
    body.update({k: v for k, v in (request.get("params") or {}).items() if k not in ("stream",)})

    started = time.perf_counter()
    with httpx.Client(timeout=120.0) as client:
        r = client.post(entry.chat_url, json=body, headers=entry.headers())
    latency = round((time.perf_counter() - started) * 1000, 1)

    if r.status_code >= 400:
        raise RuntimeError(f"upstream {r.status_code}: {r.text[:300]}")

    data = r.json()
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    replayed = {
        "text": msg.get("content") or "",
        "tool_calls": msg.get("tool_calls") or [],
        "finish_reason": choice.get("finish_reason"),
        "usage": data.get("usage") or {},
        "latency_ms": latency,
    }
    original = {
        "text": (call.response or {}).get("text", ""),
        "tool_calls": (call.response or {}).get("tool_calls") or [],
        "finish_reason": (call.response or {}).get("finish_reason"),
        "usage": (call.response or {}).get("usage") or {},
        "latency_ms": call.latency_ms,
    }
    comparison = {
        "identical": original["text"] == replayed["text"],
        "original": original,
        "replayed": replayed,
        "model": entry.model,
        "note": "identical text is expected only when sampling is deterministic "
        "and the upstream did not change; it is not guaranteed",
    }
    _emit(
        store,
        run_id,
        "replay",
        call_id=call_id,
        model=alias,
        data={"identical": comparison["identical"]},
    )
    return comparison


class RegressionStore:
    """Saved cases. Each one is self-contained.

    A case holds the request it was captured from, the answer it produced, and
    the model that produced it. It deliberately does *not* point at the run or
    call it came from: a case must keep working after that run is deleted or
    expires, which is the whole point of saving one.
    """

    def __init__(self, path=None) -> None:
        import os
        from pathlib import Path

        home = Path(os.environ.get("NAYAN_HOME", "~/.nayan")).expanduser()
        self.path = Path(path) if path else home / "regressions.json"

    def _read(self) -> list[dict[str, Any]]:
        import json

        if not self.path.is_file():
            return []
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []

    def _write(self, items: list[dict[str, Any]]) -> None:
        import json

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(items, indent=1), encoding="utf-8")

    def add(
        self,
        name: str,
        request: dict[str, Any],
        expected: dict[str, Any],
        model_alias: str,
        upstream_model: str = "",
        source: dict[str, Any] | None = None,
        comparison: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Store a case. `source` is provenance only -- nothing reads it back."""
        import uuid

        items = self._read()
        case = {
            "id": "case_" + uuid.uuid4().hex[:10],
            "name": name or "untitled",
            "created_at": time.time(),
            "model_alias": model_alias,
            "upstream_model": upstream_model,
            # everything that can change the answer has to travel with the case
            "request": {
                "messages": request.get("messages") or [],
                "params": {
                    k: v for k, v in (request.get("params") or {}).items() if k not in ("stream",)
                },
                "tools": request.get("tools"),
            },
            "expected": {
                "text": expected.get("text") or "",
                "tool_calls": expected.get("tool_calls") or [],
                "finish_reason": expected.get("finish_reason"),
            },
            "comparison": comparison or {"text": "exact", "tool_calls": "exact"},
            "source": source or {},  # run_id/call_id, for provenance only
        }
        items.append(case)
        self._write(items)
        return case

    def list(self) -> list[dict[str, Any]]:
        return self._read()

    def get(self, case_id: str) -> dict[str, Any] | None:
        return next((c for c in self._read() if c["id"] == case_id), None)

    def delete(self, case_id: str) -> bool:
        items = self._read()
        keep = [c for c in items if c["id"] != case_id]
        if len(keep) == len(items):
            return False
        self._write(keep)
        return True


def _tool_signature(calls: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Tool calls reduced to what a regression can meaningfully compare."""
    out = []
    for c in calls or []:
        fn = c.get("function") or {}
        args = fn.get("arguments")
        if not isinstance(args, str):
            import json as _json

            args = _json.dumps(args, sort_keys=True)
        out.append((str(fn.get("name") or ""), args))
    return out


def run_case(case: dict[str, Any], registry, timeout: float = 120.0) -> dict[str, Any]:
    """Execute a saved case against the current registry.

    No run, no call, no stored trace is needed -- only the case itself.
    """
    import httpx

    alias = case.get("model_alias") or ""
    entry = registry.get(alias) if alias else None
    if entry is None:
        raise ValueError(
            f"the model {alias!r} this case was captured against is not registered "
            "any more; add it again or save a new case"
        )

    req = case.get("request") or {}
    messages = req.get("messages") or []
    if not messages:
        raise ValueError("this case stored no messages, so it cannot be run")

    body = {"model": entry.model, "messages": messages}
    body.update(req.get("params") or {})
    if req.get("tools"):
        body["tools"] = req["tools"]

    started = time.perf_counter()
    with httpx.Client(timeout=timeout) as client:
        r = client.post(entry.chat_url, json=body, headers=entry.headers())
    latency = round((time.perf_counter() - started) * 1000, 1)
    if r.status_code >= 400:
        raise RuntimeError(f"upstream {r.status_code}: {r.text[:300]}")

    data = r.json()
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    actual = {
        "text": msg.get("content") or "",
        "tool_calls": msg.get("tool_calls") or [],
        "finish_reason": choice.get("finish_reason"),
    }

    expected = case.get("expected") or {}
    mode = (case.get("comparison") or {}).get("text", "exact")
    differences: list[str] = []

    if mode == "exact":
        if actual["text"] != expected.get("text", ""):
            differences.append("response text differs")
    elif mode == "contains":
        if expected.get("text", "") not in actual["text"]:
            differences.append("expected text is not contained in the response")
    # mode == "ignore": text is not compared at all

    if (case.get("comparison") or {}).get("tool_calls", "exact") == "exact":
        if _tool_signature(actual["tool_calls"]) != _tool_signature(expected.get("tool_calls")):
            differences.append("tool calls differ")

    if actual["finish_reason"] != expected.get("finish_reason"):
        differences.append(
            f"finish_reason differs ({expected.get('finish_reason')!r} -> "
            f"{actual['finish_reason']!r})"
        )

    return {
        "case_id": case.get("id"),
        "pass": not differences,
        "differences": differences,
        "expected": expected,
        "actual": actual,
        "alias": alias,
        "model": entry.model,
        "latency_ms": latency,
        "note": "identical text is not guaranteed by a model or a provider; a "
        "pass means this run matched the stored answer",
    }
