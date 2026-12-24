"""nayan.gateway -- an OpenAI-compatible door that records what walks through.

Point an existing agent at this instead of the provider and nothing else
changes: same path, same body, same streaming. What you gain is a record of
every call -- what was asked, which model answered and why, what came back.

Endpoints:

    GET  /v1/models              the aliases this gateway will route to
    POST /v1/chat/completions    streaming and non-streaming

Three headers make a run readable:

    Authorization: Bearer <gateway key>    required, it is the agent's API key
    X-Nayan-Run:   <id>                    groups calls into one execution
    X-Nayan-Task:  <name>                  what routing rules match on

Whatever the upstream returns is passed back unchanged. The trace is a copy,
never a rewrite.
"""

import hashlib
import json
import time
from typing import Any, AsyncIterator

import httpx
from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .registry import Registry
from .routing import Policy
from .runs import Call, Event, RunStore, new_call_id, new_event_id, new_run_id

#: upstream failures worth one retry on the fallback model
RETRYABLE = (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout)

router = APIRouter()

#: filled by build_router. The endpoints below are module-level on purpose:
#: FastAPI resolves their annotations against this module's globals, which is
#: not true of functions defined inside a closure.
_STATE: dict[str, Any] = {}


def build_router(
    registry: Registry, policy: Policy, store: RunStore, gateway_key: str
) -> APIRouter:
    _STATE.update(registry=registry, policy=policy, store=store, key=gateway_key)
    return router


def install(app, registry: Registry, policy: Policy, store: RunStore, gateway_key: str) -> None:
    """Attach the gateway routes to an app.

    FastAPI 0.168 wraps included routers in an internal object that does not
    preserve the dependant it was given, so `include_router` produces a route
    that fails validation. Adding the APIRoute objects directly avoids that.
    """
    _STATE.update(registry=registry, policy=policy, store=store, key=gateway_key)
    existing = {getattr(r, "path", None) for r in app.router.routes}
    for r in router.routes:
        if getattr(r, "path", None) not in existing:
            app.router.routes.append(r)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _check(authorization: str | None) -> None:
    key = _STATE.get("key", "")
    if not key:
        raise HTTPException(503, "the gateway is not enabled")
    supplied = (authorization or "").removeprefix("Bearer ").strip()
    if not supplied or supplied != key:
        raise HTTPException(401, "send the nayan gateway key as your API key")


def _error(message: str, kind: str = "invalid_request_error", code: int = 400) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": kind}}, status_code=code)


def _task_from(headers: dict[str, str], body: dict[str, Any]) -> str | None:
    """Task metadata, explicit only. Never guessed from the prompt text."""
    for k, v in headers.items():
        if k.lower() == "x-nayan-task" and v:
            return v
    meta = body.get("metadata")
    if isinstance(meta, dict) and meta.get("task"):
        return str(meta["task"])
    return None


def _usage_of(payload: dict[str, Any]) -> dict[str, Any]:
    u = payload.get("usage") or {}
    return {
        k: u.get(k)
        for k in ("prompt_tokens", "completion_tokens", "total_tokens")
        if u.get(k) is not None
    }


def _emit(store: RunStore, run_id: str, kind: str, at: float | None = None, **fields: Any) -> None:
    """Record one event. Never raises: a broken trace must not break a request."""
    try:
        store.record_event(
            Event(
                id=new_event_id(),
                run_id=run_id,
                at=at if at is not None else time.time(),
                type=kind,
                **fields,
            )
        )
    except Exception:  # noqa: BLE001
        pass


def _absorb_tool_deltas(slots: dict[int, dict[str, Any]], deltas) -> None:
    """Merge streamed tool-call fragments into whole tool calls.

    A streamed tool call arrives in pieces: an id in one chunk, the function name
    in another, and the JSON arguments spread across many. Each fragment carries
    an `index` identifying which call it belongs to, so they are accumulated per
    index rather than appended as separate calls.
    """
    for d in deltas or []:
        idx = int(d.get("index", 0) or 0)
        slot = slots.setdefault(
            idx, {"id": None, "type": "function", "function": {"name": "", "arguments": ""}}
        )
        if d.get("id"):
            slot["id"] = d["id"]
        if d.get("type"):
            slot["type"] = d["type"]
        fn = d.get("function") or {}
        for field in ("name", "arguments"):
            piece = fn.get(field)
            if piece:
                # both are streamed in fragments; OpenAI's own accumulator
                # concatenates them, and a provider that repeats a whole name
                # is non-standard
                slot["function"][field] += piece


def _observe_tool_results(store: RunStore, run_id: str, messages: list[Any]) -> None:
    """Notice tool results the agent sent back to the model.

    A ``role: tool`` message in the next request is the only evidence a gateway
    has that the model was *told* a result. It does not prove the tool ran: the
    harness wrote that message and may have truncated, summarised or rewritten
    the output on the way. So this emits ``tool_observed``, never ``tool_executed``.
    """
    try:
        run = store.get(run_id)
        if run is None:
            return
        pending: dict[str, tuple[str | None, str]] = {}
        for e in run.events:
            if e.type != "tool_requested":
                continue
            for c in (e.data or {}).get("calls") or []:
                cid = c.get("id")
                if cid:
                    pending[cid] = (e.call_id, (c.get("function") or {}).get("name") or "?")
        seen = {(x.data or {}).get("tool_call_id") for x in run.events if x.type == "tool_observed"}
        for m in messages or []:
            if not isinstance(m, dict) or m.get("role") != "tool":
                continue
            cid = m.get("tool_call_id")
            if not cid or cid in seen or cid not in pending:
                continue
            content = m.get("content")
            text = content if isinstance(content, str) else json.dumps(content, default=str)
            call_id, name = pending[cid]
            _emit(
                store,
                run_id,
                "tool_observed",
                call_id=call_id,
                tool=name,
                data={
                    "tool_call_id": cid,
                    "chars": len(text),
                    "digest": hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16],
                    "preview": text[:160],
                    "note": "the model was told this; the tool was not observed running",
                },
            )
    except Exception:  # noqa: BLE001
        pass


def _sse_error(message: str) -> bytes:
    return (f"data: {json.dumps({'error': {'message': message}})}\n\n").encode()


# ---------------------------------------------------------------------------
# endpoints
# ---------------------------------------------------------------------------
@router.get("/v1/models")
def list_models(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _check(authorization)
    now = int(time.time())
    return {
        "object": "list",
        "data": [
            {
                "id": m.alias,
                "object": "model",
                "created": now,
                "owned_by": m.provider,
                "root": m.model,
            }
            for m in _STATE["registry"].models
        ],
    }


@router.post("/v1/chat/completions")
async def chat_completions(
    body: dict,
    authorization: str | None = Header(default=None),
    x_nayan_task: str | None = Header(default=None),
    x_nayan_run: str | None = Header(default=None),
    x_nayan_app: str | None = Header(default=None),
):
    _check(authorization)
    registry: Registry = _STATE["registry"]
    policy: Policy = _STATE["policy"]
    store: RunStore = _STATE["store"]

    if not isinstance(body, dict):
        return _error("body must be a JSON object")

    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return _error("messages must be a non-empty list")

    hdrs = {
        k: v
        for k, v in (
            ("x-nayan-task", x_nayan_task),
            ("x-nayan-run", x_nayan_run),
            ("x-nayan-app", x_nayan_app),
        )
        if v
    }
    task = _task_from(hdrs, body)
    requested = body.get("model")
    known = registry.aliases()

    decision = policy.resolve(requested, task, known)
    if decision is None:
        return _error(
            "no model could be selected: the request named no registered alias, "
            f"no rule matched task {task!r}, and no default is set",
            kind="routing_error",
            code=422,
        )

    entry = registry.get(decision.model)
    if entry is None:
        return _error(f"{decision.model!r} is not registered", "routing_error", 422)

    run_id = hdrs.get("x-nayan-run") or new_run_id()
    # before this call's own events: whatever the agent sent back from a tool
    _observe_tool_results(store, run_id, messages)
    app_name = hdrs.get("x-nayan-app", "")
    stream = bool(body.get("stream"))

    # one timestamp for the whole arrival, so the call and its opening events
    # land in the timeline in a readable order rather than microseconds apart
    now = time.time()
    call = Call(
        id=new_call_id(),
        at=now,
        requested_model=requested,
        task=task,
        decision=decision.to_dict(),
        headers=hdrs,
        streamed=stream,
        request={
            "messages": messages,
            "params": {k: v for k, v in body.items() if k not in ("messages", "model")},
            "tools": body.get("tools"),
            "model_alias": decision.model,
        },
    )
    started = time.perf_counter()
    payload = dict(body)
    payload["model"] = entry.model

    # ---- events ---------------------------------------------------------
    # wall-clock for the timeline; `started` is a monotonic clock for latency
    first_call = store.get(run_id) is None
    if first_call:
        _emit(
            store,
            run_id,
            "run_started",
            at=now,
            source="observed",
            data={"app": app_name, "requested": requested, "task": task},
        )
    _emit(
        store,
        run_id,
        "routing_decision",
        at=now,
        call_id=call.id,
        model=decision.model,
        data=decision.to_dict(),
    )
    _emit(
        store,
        run_id,
        "model_request",
        at=now,
        call_id=call.id,
        model=decision.model,
        data={"messages": len(messages), "stream": stream, "upstream_model": entry.model},
    )

    # ---- streaming -----------------------------------------------------
    if stream:

        async def relay() -> AsyncIterator[bytes]:
            text_parts: list[str] = []
            tool_slots: dict[int, dict[str, Any]] = {}
            finish = None
            attempts: list[tuple[Any, str]] = [(entry, decision.model)]
            fb = policy.fallback_for(decision.model, known)
            if fb:
                attempts.append((registry.get(fb), fb))

            try:
                for i, (target, alias) in enumerate(attempts):
                    forwarded = False
                    try:
                        async with httpx.AsyncClient(timeout=None) as client:
                            async with client.stream(
                                "POST",
                                target.chat_url,
                                json=dict(payload, model=target.model),
                                headers=target.headers(),
                            ) as upstream:
                                if upstream.status_code >= 400:
                                    detail = (await upstream.aread()).decode("utf-8", "replace")
                                    if i == 0 and len(attempts) > 1:
                                        call.error = f"upstream {upstream.status_code}"
                                        _emit(
                                            store,
                                            run_id,
                                            "fallback_used",
                                            call_id=call.id,
                                            model=alias,
                                            data={"from": decision.model, "reason": call.error},
                                        )
                                        continue
                                    call.error = f"upstream {upstream.status_code}: {detail[:300]}"
                                    yield _sse_error(call.error)
                                    return
                                async for line in upstream.aiter_lines():
                                    if not line:
                                        continue
                                    forwarded = True
                                    yield (line + "\n\n").encode()
                                    if not line.startswith("data: "):
                                        continue
                                    chunk = line[6:].strip()
                                    if chunk == "[DONE]":
                                        continue
                                    try:
                                        obj = json.loads(chunk)
                                    except ValueError:
                                        continue
                                    for ch in obj.get("choices", []):
                                        delta = ch.get("delta") or {}
                                        if delta.get("content"):
                                            text_parts.append(delta["content"])
                                        _absorb_tool_deltas(tool_slots, delta.get("tool_calls"))
                                        if ch.get("finish_reason"):
                                            finish = ch["finish_reason"]
                                call.served_by = alias
                                if alias != decision.model:
                                    call.fallback_used = alias
                                return
                    except Exception as exc:  # noqa: BLE001
                        # only safe to try the fallback if nothing reached the client
                        if not forwarded and i == 0 and len(attempts) > 1:
                            call.error = f"{type(exc).__name__}: {exc}"
                            _emit(
                                store,
                                run_id,
                                "fallback_used",
                                call_id=call.id,
                                model=attempts[1][1],
                                data={"from": decision.model, "reason": call.error},
                            )
                            continue
                        call.error = (
                            f"{type(exc).__name__}: {exc}"
                            if not forwarded
                            else "stream interrupted after output started; "
                            "not restarted, because bytes had already been sent"
                        )
                        yield _sse_error(call.error)
                        return
            finally:
                call.latency_ms = round((time.perf_counter() - started) * 1000, 1)
                assembled = [tool_slots[k] for k in sorted(tool_slots)]
                call.response = {
                    "text": "".join(text_parts),
                    "tool_calls": assembled,
                    "finish_reason": finish,
                    "usage": None,
                }
                store.record(run_id, call, app_name)
                _emit(
                    store,
                    run_id,
                    "model_response",
                    call_id=call.id,
                    model=call.served_by or decision.model,
                    duration_ms=call.latency_ms,
                    error=call.error,
                    data={
                        "chars": len(call.response["text"]),
                        "tool_calls": len(assembled),
                        "streamed": True,
                    },
                )
                if assembled:
                    _emit(
                        store,
                        run_id,
                        "tool_requested",
                        call_id=call.id,
                        model=call.served_by or decision.model,
                        data={
                            "calls": assembled,
                            "note": "the model asked for a tool; nayan did not run it",
                        },
                    )

        return StreamingResponse(
            relay(),
            media_type="text/event-stream",
            headers={"X-Nayan-Run": run_id, "X-Nayan-Model": decision.model},
        )

    # ---- one shot ------------------------------------------------------
    try:
        async with httpx.AsyncClient(timeout=300.0) as client:
            r = await client.post(entry.chat_url, json=payload, headers=entry.headers())
    except RETRYABLE as exc:
        call.error = f"{type(exc).__name__}: {exc}"
        fallback = policy.fallback_for(decision.model, known)
        if not fallback:
            call.latency_ms = round((time.perf_counter() - started) * 1000, 1)
            store.record(run_id, call, app_name)
            return _error(f"upstream unreachable: {call.error}", "upstream_error", 502)
        call.fallback_used = fallback
        _emit(
            store,
            run_id,
            "fallback_used",
            call_id=call.id,
            model=fallback,
            data={"from": decision.model, "reason": call.error},
        )
        entry = registry.get(fallback)
        payload["model"] = entry.model
        try:
            async with httpx.AsyncClient(timeout=300.0) as client:
                r = await client.post(entry.chat_url, json=payload, headers=entry.headers())
            call.error = None
        except Exception as exc2:  # noqa: BLE001
            call.latency_ms = round((time.perf_counter() - started) * 1000, 1)
            call.error = f"fallback also failed: {type(exc2).__name__}: {exc2}"
            store.record(run_id, call, app_name)
            return _error(call.error, "upstream_error", 502)
    except Exception as exc:  # noqa: BLE001
        call.latency_ms = round((time.perf_counter() - started) * 1000, 1)
        call.error = f"{type(exc).__name__}: {exc}"
        store.record(run_id, call, app_name)
        return _error(call.error, "upstream_error", 502)

    call.latency_ms = round((time.perf_counter() - started) * 1000, 1)
    try:
        data = r.json()
    except ValueError:
        call.error = "upstream returned a non-JSON body"
        store.record(run_id, call, app_name)
        return _error(call.error, "upstream_error", 502)

    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    call.response = {
        "text": msg.get("content") or "",
        "tool_calls": msg.get("tool_calls") or [],
        "finish_reason": choice.get("finish_reason"),
        "usage": _usage_of(data),
    }
    if r.status_code >= 400:
        call.error = f"upstream {r.status_code}: {str(data)[:300]}"
    call.served_by = call.fallback_used or decision.model
    store.record(run_id, call, app_name)
    _emit(
        store,
        run_id,
        "model_response",
        call_id=call.id,
        model=call.served_by or decision.model,
        duration_ms=call.latency_ms,
        error=call.error,
        data={
            "chars": len(call.response["text"]),
            "tool_calls": len(call.response["tool_calls"]),
            "usage": call.response["usage"],
        },
    )
    if call.response["tool_calls"]:
        _emit(
            store,
            run_id,
            "tool_requested",
            call_id=call.id,
            model=decision.model,
            data={
                "calls": call.response["tool_calls"],
                "note": "the model asked for a tool; nayan did not run it",
            },
        )

    out = JSONResponse(data, status_code=r.status_code)
    out.headers["X-Nayan-Run"] = run_id
    # the model that actually answered, not the one routing first chose
    out.headers["X-Nayan-Model"] = call.served_by
    if call.fallback_used:
        out.headers["X-Nayan-Fallback"] = decision.model
    return out
