"""Streaming: assembling fragmented tool calls, and falling back safely.

A streamed tool call is not one object; it arrives as an index plus fragments of
a function name and a JSON argument string. And a stream that has already sent
bytes to the client cannot be restarted -- so the fallback rules differ between
streaming and non-streaming.
"""

import json
import socket
import threading
import time

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient

from nayan.registry import ModelEntry, Registry
from nayan.routing import Policy, Rule
from nayan.runs import RunStore

STUB = FastAPI()


def _chunk(delta, finish=None):
    return (
        "data: "
        + json.dumps({"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
        + "\n\n"
    ).encode()


@STUB.get("/v1/models")
def _models():
    return {"object": "list", "data": [{"id": "m1"}, {"id": "m2"}]}


@STUB.post("/v1/chat/completions")
async def _chat(request: Request):
    body = await request.json()
    user = next((m.get("content") for m in body["messages"] if m.get("role") == "user"), "")

    if user == "http-error":
        return JSONResponse({"error": {"message": "upstream exploded"}}, status_code=500)

    if user == "toolstream" and body.get("stream"):

        def gen():
            # two simultaneous tool calls, every field fragmented
            yield _chunk(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_a",
                            "type": "function",
                            "function": {"name": "sea", "arguments": ""},
                        }
                    ]
                }
            )
            yield _chunk(
                {"tool_calls": [{"index": 0, "function": {"name": "rch", "arguments": '{"q":'}}]}
            )
            yield _chunk(
                {
                    "tool_calls": [
                        {
                            "index": 1,
                            "id": "call_b",
                            "type": "function",
                            "function": {"name": "calc", "arguments": ""},
                        }
                    ]
                }
            )
            yield _chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"docs"}'}}]})
            yield _chunk({"tool_calls": [{"index": 1, "function": {"arguments": '{"x":1}'}}]})
            yield _chunk({}, finish="tool_calls")
            yield b"data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    if user == "die" and body.get("stream"):

        def gen():
            yield _chunk({"content": "partial "})
            raise RuntimeError("upstream dropped the connection")

        return StreamingResponse(gen(), media_type="text/event-stream")

    if body.get("stream"):

        def gen():
            for piece in ["hel", "lo"]:
                yield _chunk({"content": piece})
            yield _chunk({}, finish="stop")
            yield b"data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    return {
        "id": "x",
        "object": "chat.completion",
        "model": body.get("model"),
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hello"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"total_tokens": 3},
    }


def _port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _dead_port():
    """A port nothing is listening on."""
    p = _port()
    return p


@pytest.fixture(scope="module")
def upstream():
    port = _port()
    srv = uvicorn.Server(uvicorn.Config(STUB, host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=srv.run, daemon=True).start()
    for _ in range(100):
        try:
            httpx.get(f"http://127.0.0.1:{port}/v1/models", timeout=0.5)
            break
        except Exception:
            time.sleep(0.05)
    yield f"http://127.0.0.1:{port}/v1"
    srv.should_exit = True


def _client(tmp_path, upstream, primary=None, fallback=None):
    from nayan.gateway import install

    reg = Registry(gateway_key="k")
    reg.add(ModelEntry(alias="primary", model="m1", base_url=primary or upstream))
    reg.add(ModelEntry(alias="backup", model="m2", base_url=fallback or upstream))
    pol = Policy(default="primary", fallback="backup")
    store = RunStore(root=tmp_path / "runs")
    app = FastAPI()
    install(app, reg, pol, store, "k")
    return TestClient(app), store


AUTH = {"Authorization": "Bearer k"}


def _stream(client, text, run_id):
    with client.stream(
        "POST",
        "/v1/chat/completions",
        headers={**AUTH, "X-Nayan-Run": run_id},
        json={"messages": [{"role": "user", "content": text}], "stream": True},
    ) as r:
        return b"".join(r.iter_bytes()).decode()


# -- tool-call assembly -----------------------------------------------------
def test_fragmented_tool_calls_are_assembled_by_index(tmp_path, upstream):
    client, store = _client(tmp_path, upstream)
    _stream(client, "toolstream", "r-tools")
    calls = store.get("r-tools").calls[0].response["tool_calls"]

    assert len(calls) == 2, "two tool calls arrived in fragments; two must be stored"
    assert calls[0]["id"] == "call_a"
    assert calls[0]["function"]["name"] == "search", "the name was split across chunks"
    assert json.loads(calls[0]["function"]["arguments"]) == {"q": "docs"}
    assert calls[1]["id"] == "call_b"
    assert calls[1]["function"]["name"] == "calc"
    assert json.loads(calls[1]["function"]["arguments"]) == {"x": 1}


def test_assembled_tool_calls_match_the_non_streaming_shape(tmp_path, upstream):
    client, store = _client(tmp_path, upstream)
    _stream(client, "toolstream", "r-shape")
    for call in store.get("r-shape").calls[0].response["tool_calls"]:
        assert set(call) == {"id", "type", "function"}
        assert set(call["function"]) == {"name", "arguments"}
        assert isinstance(call["function"]["arguments"], str)


def test_streamed_text_is_still_assembled(tmp_path, upstream):
    client, store = _client(tmp_path, upstream)
    _stream(client, "hello there", "r-text")
    call = store.get("r-text").calls[0]
    assert call.response["text"] == "hello"
    assert call.response["finish_reason"] == "stop"


# -- streaming fallback -----------------------------------------------------
def test_primary_connection_failure_falls_back_before_any_output(tmp_path, upstream):
    client, store = _client(tmp_path, upstream, primary=f"http://127.0.0.1:{_dead_port()}/v1")
    _stream(client, "hello", "r-fb")
    call = store.get("r-fb").calls[0]
    assert call.response["text"] == "hello", "the fallback should have served the stream"
    assert call.served_by == "backup"
    assert call.fallback_used == "backup"
    types = [e.type for e in store.get("r-fb").events]
    assert "fallback_used" in types
    assert call.decision["model"] == "primary", "the original decision must be preserved"


def test_fallback_model_identity_is_in_the_events(tmp_path, upstream):
    client, store = _client(tmp_path, upstream, primary=f"http://127.0.0.1:{_dead_port()}/v1")
    _stream(client, "hi", "r-fbid")
    responses = [e for e in store.get("r-fbid").events if e.type == "model_response"]
    assert responses and responses[-1].model == "backup"


def test_no_fallback_after_output_has_started(tmp_path, upstream):
    client, store = _client(tmp_path, upstream)
    _stream(client, "die", "r-die")
    call = store.get("r-die").calls[0]
    assert call.error and "not restarted" in call.error
    assert call.fallback_used is None, "a stream that already sent bytes must not be restarted"


def test_upstream_http_error_streams_a_clear_error(tmp_path, upstream):
    client, store = _client(tmp_path, upstream)
    body = _stream(client, "http-error", "r-500")
    assert "error" in body
    call = store.get("r-500").calls[0]
    assert "500" in (call.error or "")


def test_both_models_failing_reports_the_failure(tmp_path, upstream):
    dead = f"http://127.0.0.1:{_dead_port()}/v1"
    client, store = _client(tmp_path, upstream, primary=dead, fallback=dead)
    body = _stream(client, "hello", "r-both")
    assert "error" in body
    call = store.get("r-both").calls[0]
    assert call.error is not None
    assert call.served_by is None


def test_non_streaming_fallback_reports_the_serving_model(tmp_path, upstream):
    client, store = _client(tmp_path, upstream, primary=f"http://127.0.0.1:{_dead_port()}/v1")
    r = client.post(
        "/v1/chat/completions",
        headers={**AUTH, "X-Nayan-Run": "r-nsfb"},
        json={"messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 200
    assert r.headers["x-nayan-model"] == "backup"
    assert r.headers["x-nayan-fallback"] == "primary"
    assert store.get("r-nsfb").calls[0].served_by == "backup"
