"""The gateway: routing, forwarding, capture, and what it must never store.

These run against a real stub upstream on a real port, because the thing being
tested is HTTP forwarding -- a mock would prove nothing about it.
"""

import json
import socket
import threading
import time

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from nayan.registry import ModelEntry, Registry
from nayan.routing import Policy, Rule
from nayan.runs import Call, RunStore, new_call_id

# ---------------------------------------------------------------------------
# a stub upstream that behaves like an OpenAI-compatible server
# ---------------------------------------------------------------------------
UPSTREAM = FastAPI()
SEEN = []


@UPSTREAM.get("/v1/models")
def _models():
    return {"object": "list", "data": [{"id": "qwen3:4b"}, {"id": "llama3.2:1b"}]}


@UPSTREAM.post("/v1/chat/completions")
async def _chat(request: Request):
    body = await request.json()
    SEEN.append(body)
    user = next((m.get("content") for m in body["messages"] if m.get("role") == "user"), "")
    if body.get("stream"):
        from fastapi.responses import StreamingResponse

        def gen():
            for piece in ["echo", ": ", str(user)]:
                yield f"data: {json.dumps({'choices': [{'delta': {'content': piece}}]})}\n\n".encode()
            yield b"data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")
    msg = {"role": "assistant", "content": f"echo: {user}"}
    if body.get("tools"):
        msg = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": body["tools"][0]["function"]["name"], "arguments": "{}"},
                }
            ],
        }
    return {
        "id": "x",
        "object": "chat.completion",
        "model": body.get("model"),
        "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture(scope="module")
def upstream_url():
    port = _free_port()
    server = uvicorn.Server(
        uvicorn.Config(UPSTREAM, host="127.0.0.1", port=port, log_level="error")
    )
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    for _ in range(100):
        try:
            httpx.get(f"http://127.0.0.1:{port}/v1/models", timeout=0.5)
            break
        except Exception:
            time.sleep(0.05)
    yield f"http://127.0.0.1:{port}/v1"
    server.should_exit = True


# ---------------------------------------------------------------------------
# routing
# ---------------------------------------------------------------------------
def test_explicit_alias_wins():
    p = Policy(default="llama")
    p.add_rule(Rule(task="coding", model="qwen", priority=1))
    d = p.resolve("llama", "coding", ["qwen", "llama"])
    assert d.model == "llama" and d.reason == "explicit"


def test_rule_beats_default_by_priority():
    p = Policy(default="llama")
    p.add_rule(Rule(task="coding", model="llama", priority=50))
    p.add_rule(Rule(task="coding", model="qwen", priority=10))
    d = p.resolve(None, "coding", ["qwen", "llama"])
    assert d.model == "qwen", "lower priority number should win"
    assert d.reason == "rule" and d.rule["priority"] == 10


def test_disabled_rule_is_skipped():
    p = Policy(default="llama")
    p.add_rule(Rule(task="coding", model="qwen", priority=1, enabled=False))
    assert p.resolve(None, "coding", ["qwen", "llama"]).reason == "default"


def test_unknown_task_falls_through_to_default():
    p = Policy(default="llama")
    p.add_rule(Rule(task="coding", model="qwen", priority=1))
    assert p.resolve(None, "poetry", ["qwen", "llama"]).model == "llama"


def test_no_default_and_no_match_returns_none():
    assert Policy().resolve(None, "coding", ["qwen"]) is None


def test_rule_pointing_at_an_unregistered_model_is_ignored():
    p = Policy(default="llama")
    p.add_rule(Rule(task="coding", model="ghost", priority=1))
    assert p.resolve(None, "coding", ["llama"]).model == "llama"


def test_fallback_is_never_the_same_model():
    p = Policy(default="qwen", fallback="qwen")
    assert p.fallback_for("qwen", ["qwen"]) is None
    p.fallback = "small"
    assert p.fallback_for("qwen", ["qwen", "small"]) == "small"


# ---------------------------------------------------------------------------
# the store
# ---------------------------------------------------------------------------
def test_a_key_is_never_written_to_disk(tmp_path):
    store = RunStore(root=tmp_path)
    call = Call(
        id=new_call_id(),
        at=time.time(),
        requested_model="qwen",
        task=None,
        decision={"model": "qwen"},
        request={"messages": [{"role": "user", "content": "hi"}]},
        response={"text": "hello"},
        headers={"Authorization": "Bearer sk-live-secret", "X-Nayan-Task": "coding"},
    )
    store.record("run_x", call)
    raw = (tmp_path / "run_x.json").read_text(encoding="utf-8")
    assert "sk-live-secret" not in raw
    assert "<redacted>" in raw
    assert "coding" in raw, "non-secret headers are still useful and must survive"


def test_capture_bodies_off_keeps_only_shapes(tmp_path):
    store = RunStore(root=tmp_path, capture_bodies=False)
    call = Call(
        id=new_call_id(),
        at=time.time(),
        requested_model="qwen",
        task=None,
        decision={},
        request={"messages": [{"role": "user", "content": "secret plan"}]},
        response={"text": "the answer is 42"},
    )
    store.record("run_y", call)
    raw = (tmp_path / "run_y.json").read_text(encoding="utf-8")
    assert "secret plan" not in raw and "the answer is 42" not in raw
    assert '"digest"' in raw and '"chars"' in raw


def test_retention_deletes_old_runs(tmp_path):
    store = RunStore(root=tmp_path, retention_days=1)
    call = Call(
        id=new_call_id(),
        at=0,
        requested_model=None,
        task=None,
        decision={},
        request={},
        response={},
    )
    store.record("old", call)
    p = tmp_path / "old.json"
    import os

    os.utime(p, (time.time() - 3 * 86400,) * 2)
    assert store.purge_expired() == 1
    assert not p.exists()


# ---------------------------------------------------------------------------
# the gateway over HTTP
# ---------------------------------------------------------------------------
@pytest.fixture()
def gateway(tmp_path, upstream_url):
    from nayan.gateway import install as install_gateway
    from fastapi import FastAPI as F

    reg = Registry(gateway_key="nayan-test-key")
    reg.add(ModelEntry(alias="qwen", model="qwen3:4b", base_url=upstream_url, provider="ollama"))
    reg.add(
        ModelEntry(alias="llama", model="llama3.2:1b", base_url=upstream_url, provider="ollama")
    )
    policy = Policy(default="llama")
    policy.add_rule(Rule(task="coding", model="qwen", priority=10))
    store = RunStore(root=tmp_path / "runs")

    app = F()
    install_gateway(app, reg, policy, store, "nayan-test-key")
    return TestClient(app), store, reg


AUTH = {"Authorization": "Bearer nayan-test-key"}


def test_without_the_key_nothing_is_served(gateway):
    client, _, _ = gateway
    assert (
        client.post(
            "/v1/chat/completions", json={"messages": [{"role": "user", "content": "x"}]}
        ).status_code
        == 401
    )
    assert client.get("/v1/models").status_code == 401


def test_models_lists_aliases(gateway):
    client, _, _ = gateway
    r = client.get("/v1/models", headers=AUTH)
    assert r.status_code == 200
    assert {m["id"] for m in r.json()["data"]} == {"qwen", "llama"}


def test_a_coding_task_reaches_qwen(gateway):
    client, store, _ = gateway
    SEEN.clear()
    r = client.post(
        "/v1/chat/completions",
        headers={**AUTH, "X-Nayan-Task": "coding"},
        json={"messages": [{"role": "user", "content": "write a loop"}]},
    )

    assert r.status_code == 200, r.text
    assert r.json()["choices"][0]["message"]["content"] == "echo: write a loop"
    assert SEEN[-1]["model"] == "qwen3:4b", "the upstream must be called with its own model name"
    assert r.headers["x-nayan-model"] == "qwen"


def test_no_task_uses_the_default(gateway):
    client, _, _ = gateway
    r = client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"messages": [{"role": "user", "content": "hello"}]},
    )
    assert r.headers["x-nayan-model"] == "llama"


def test_the_call_is_recorded_with_its_reason(gateway):
    client, store, _ = gateway
    r = client.post(
        "/v1/chat/completions",
        headers={**AUTH, "X-Nayan-Task": "coding", "X-Nayan-Run": "run-abc"},
        json={"messages": [{"role": "user", "content": "hi"}]},
    )
    run = store.get("run-abc")
    assert run is not None and len(run.calls) == 1
    call = run.calls[0]
    assert call.decision["reason"] == "rule"
    assert call.response["text"] == "echo: hi"
    assert call.latency_ms > 0


def test_streaming_is_relayed_and_assembled(gateway):
    client, store, _ = gateway
    with client.stream(
        "POST",
        "/v1/chat/completions",
        headers={**AUTH, "X-Nayan-Run": "run-stream"},
        json={"messages": [{"role": "user", "content": "yo"}], "stream": True},
    ) as r:
        body = b"".join(r.iter_bytes()).decode()
    assert "data: [DONE]" in body
    run = store.get("run-stream")
    assert run.calls[0].streamed is True
    assert run.calls[0].response["text"] == "echo: yo"


def test_tool_calls_are_captured(gateway):
    client, store, _ = gateway
    tools = [{"type": "function", "function": {"name": "search", "parameters": {}}}]
    client.post(
        "/v1/chat/completions",
        headers={**AUTH, "X-Nayan-Run": "run-tool"},
        json={"messages": [{"role": "user", "content": "find it"}], "tools": tools},
    )
    call = store.get("run-tool").calls[0]
    assert call.response["tool_calls"][0]["function"]["name"] == "search"


def test_nothing_selectable_is_a_clear_error(gateway):
    client, _, reg = gateway
    reg.models.clear()
    r = client.post(
        "/v1/chat/completions", headers=AUTH, json={"messages": [{"role": "user", "content": "x"}]}
    )
    assert r.status_code == 422
    assert "no model could be selected" in r.json()["error"]["message"]


def test_an_unreachable_model_uses_the_fallback_once(tmp_path):
    from nayan.gateway import install as install_gateway
    from fastapi import FastAPI as F

    reg = Registry(gateway_key="k")
    reg.add(ModelEntry(alias="dead", model="gone", base_url="http://127.0.0.1:9/v1"))
    policy = Policy(default="dead", fallback="dead")
    app = F()
    install_gateway(app, reg, policy, RunStore(root=tmp_path), "k")
    c = TestClient(app)
    r = c.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer k"},
        json={"messages": [{"role": "user", "content": "x"}]},
    )
    assert r.status_code == 502
    assert "fallback" not in r.json()["error"]["message"], "a model must never fall back to itself"
