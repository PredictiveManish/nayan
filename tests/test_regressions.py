"""Regression cases must be self-contained.

The point of saving a case is that it keeps working after the run it came from
is gone. These tests delete the source run and check the case still executes.
"""

import socket
import threading
import time

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from nayan.investigate import RegressionStore, run_case
from nayan.registry import ModelEntry, Registry

STUB = FastAPI()
MODE = {"text": "hello"}


@STUB.get("/v1/models")
def _models():
    return {"object": "list", "data": [{"id": "m1"}]}


@STUB.post("/v1/chat/completions")
async def _chat(request: Request):
    body = await request.json()
    if body.get("tools"):
        return {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "t1",
                                "type": "function",
                                "function": {"name": "search", "arguments": '{"q":"x"}'},
                            }
                        ],
                    },
                }
            ],
            "usage": {"total_tokens": 4},
        }
    return {
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": MODE["text"]},
            }
        ],
        "usage": {"total_tokens": 2},
    }


def _port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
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


@pytest.fixture()
def reg(upstream):
    r = Registry(gateway_key="k")
    r.add(ModelEntry(alias="qwen", model="m1", base_url=upstream))
    return r


@pytest.fixture()
def store(tmp_path):
    return RegressionStore(path=tmp_path / "cases.json")


def _case(store, **kw):
    defaults = dict(
        name="greeting",
        request={"messages": [{"role": "user", "content": "hi"}], "params": {}},
        expected={"text": "hello", "tool_calls": [], "finish_reason": "stop"},
        model_alias="qwen",
        upstream_model="m1",
    )
    defaults.update(kw)
    return store.add(**defaults)


# -- self-containment -------------------------------------------------------
def test_a_case_runs_without_its_source_run(store, reg):
    case = _case(store, source={"run_id": "run-deleted", "call_id": "call-gone"})
    out = run_case(case, reg)
    assert out["pass"] is True
    assert out["actual"]["text"] == "hello"
    assert out["model"] == "m1"


def test_a_case_holds_everything_it_needs(store):
    case = _case(store)
    assert case["model_alias"] == "qwen"
    assert case["request"]["messages"][0]["content"] == "hi"
    assert case["expected"]["text"] == "hello"
    assert "run_id" not in case["request"]


def test_the_source_run_id_is_provenance_only(store, reg):
    case = _case(store, source={"run_id": "run-1", "call_id": "call-1"})
    assert case["source"]["run_id"] == "run-1"
    assert run_case(case, reg)["pass"] is True  # never read back


# -- comparison -------------------------------------------------------------
def test_a_changed_response_fails(store, reg):
    case = _case(store, expected={"text": "goodbye", "tool_calls": [], "finish_reason": "stop"})
    out = run_case(case, reg)
    assert out["pass"] is False
    assert "response text differs" in out["differences"]


def test_a_changed_finish_reason_fails(store, reg):
    case = _case(store, expected={"text": "hello", "tool_calls": [], "finish_reason": "length"})
    out = run_case(case, reg)
    assert out["pass"] is False
    assert any("finish_reason" in d for d in out["differences"])


def test_tool_call_differences_are_detected(store, reg):
    tools = [{"type": "function", "function": {"name": "search", "parameters": {}}}]
    case = store.add(
        name="tools",
        request={"messages": [{"role": "user", "content": "find"}], "params": {}, "tools": tools},
        expected={
            "text": "",
            "finish_reason": "tool_calls",
            "tool_calls": [
                {
                    "id": "t1",
                    "type": "function",
                    "function": {"name": "different", "arguments": "{}"},
                }
            ],
        },
        model_alias="qwen",
    )
    out = run_case(case, reg)
    assert out["pass"] is False
    assert "tool calls differ" in out["differences"]


def test_matching_tool_calls_pass(store, reg):
    tools = [{"type": "function", "function": {"name": "search", "parameters": {}}}]
    case = store.add(
        name="tools ok",
        request={"messages": [{"role": "user", "content": "find"}], "params": {}, "tools": tools},
        expected={
            "text": "",
            "finish_reason": "tool_calls",
            "tool_calls": [
                {
                    "id": "t1",
                    "type": "function",
                    "function": {"name": "search", "arguments": '{"q":"x"}'},
                }
            ],
        },
        model_alias="qwen",
    )
    assert run_case(case, reg)["pass"] is True


def test_contains_mode_tolerates_extra_text(store, reg):
    MODE["text"] = "well, hello there"
    try:
        case = _case(
            store,
            comparison={"text": "contains", "tool_calls": "exact"},
            expected={"text": "hello", "tool_calls": [], "finish_reason": "stop"},
        )
        assert run_case(case, reg)["pass"] is True
    finally:
        MODE["text"] = "hello"


def test_ignore_mode_does_not_compare_text(store, reg):
    case = _case(
        store,
        comparison={"text": "ignore", "tool_calls": "exact"},
        expected={"text": "anything", "tool_calls": [], "finish_reason": "stop"},
    )
    assert run_case(case, reg)["pass"] is True


# -- failure modes ----------------------------------------------------------
def test_an_unregistered_model_is_a_clear_error(store, reg):
    case = _case(store, model_alias="gone")
    with pytest.raises(ValueError, match="not registered"):
        run_case(case, reg)


def test_a_case_with_no_messages_is_refused(store, reg):
    case = _case(store, request={"messages": [], "params": {}})
    with pytest.raises(ValueError, match="no messages"):
        run_case(case, reg)


def test_an_unreachable_upstream_raises(store):
    r = Registry(gateway_key="k")
    r.add(ModelEntry(alias="dead", model="m1", base_url="http://127.0.0.1:9/v1"))
    case = _case(store, model_alias="dead")
    with pytest.raises(Exception):
        run_case(case, r)
