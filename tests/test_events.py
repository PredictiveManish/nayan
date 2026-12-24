"""Execution events, the timeline, investigation and replay.

The distinction these tests protect: nayan *observes* a model asking for a tool,
but a tool actually running is only known if an integration *reports* it. The
timeline must never blur the two, and a reproduction must never be presented as
the original execution.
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

from nayan.investigate import RegressionStore, investigate_call, prompt_from, replay_call
from nayan.registry import ModelEntry, Registry
from nayan.routing import Policy, Rule
from nayan.runs import Call, Event, RunStore, new_call_id, new_event_id

STUB = FastAPI()


@STUB.get("/v1/models")
def _models():
    return {"object": "list", "data": [{"id": "qwen3:4b"}]}


@STUB.post("/v1/chat/completions")
async def _chat(request: Request):
    body = await request.json()
    user = next((m.get("content") for m in body["messages"] if m.get("role") == "user"), "")
    msg = {"role": "assistant", "content": f"echo: {user}"}
    if body.get("tools"):
        msg = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "t1",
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
        "usage": {"total_tokens": 5},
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
def wired(tmp_path, upstream):
    from nayan.gateway import install

    reg = Registry(gateway_key="k")
    reg.add(ModelEntry(alias="qwen", model="qwen3:4b", base_url=upstream))
    pol = Policy(default="qwen")
    pol.add_rule(Rule(task="coding", model="qwen", priority=10))
    store = RunStore(root=tmp_path / "runs")
    app = FastAPI()
    install(app, reg, pol, store, "k")
    return TestClient(app), store, reg


AUTH = {"Authorization": "Bearer k"}


# -- the event model --------------------------------------------------------
def test_unknown_event_types_and_sources_are_rejected():
    with pytest.raises(ValueError):
        Event(id="e", run_id="r", at=0, type="tool_finished")
    with pytest.raises(ValueError):
        Event(id="e", run_id="r", at=0, type="tool_result", source="guessed")


def test_events_round_trip_and_sort_by_time(tmp_path):
    store = RunStore(root=tmp_path)
    store.record_event(Event(id=new_event_id(), run_id="r1", at=200, type="run_completed"))
    store.record_event(Event(id=new_event_id(), run_id="r1", at=100, type="run_started"))
    run = store.get("r1")
    assert [e.type for e in run.events] == ["run_started", "run_completed"]


def test_old_run_files_without_events_still_load(tmp_path):
    p = tmp_path / "legacy.json"
    p.write_text(
        json.dumps(
            {
                "id": "legacy",
                "created_at": 1,
                "calls": [
                    {
                        "id": "c1",
                        "at": 2,
                        "requested_model": None,
                        "task": None,
                        "decision": {},
                        "request": {},
                        "response": {},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    run = RunStore(root=tmp_path).get("legacy")
    assert run is not None and run.events == [] and len(run.calls) == 1


def test_timeline_puts_the_call_between_request_and_response(tmp_path):
    store = RunStore(root=tmp_path)
    base = 1000.0
    store.record_event(Event(id=new_event_id(), run_id="r", at=base, type="run_started"))
    store.record_event(Event(id=new_event_id(), run_id="r", at=base, type="model_request"))
    store.record_event(Event(id=new_event_id(), run_id="r", at=base, type="model_response"))
    store.record(
        "r",
        Call(
            id="c1", at=base, requested_model=None, task=None, decision={}, request={}, response={}
        ),
    )
    kinds = [i.get("type") or i.get("kind") for i in store.timeline("r")]
    assert kinds == ["run_started", "model_request", "call", "model_response"]


# -- what the gateway emits -------------------------------------------------
def test_a_call_emits_the_expected_events_in_order(wired):
    client, store, _ = wired
    client.post(
        "/v1/chat/completions",
        headers={**AUTH, "X-Nayan-Run": "r-ev", "X-Nayan-Task": "coding"},
        json={"messages": [{"role": "user", "content": "hi"}]},
    )
    types = [e.type for e in store.get("r-ev").events]
    assert types[:4] == ["run_started", "routing_decision", "model_request", "model_response"]


def test_a_tool_request_is_observed_not_executed(wired):
    client, store, _ = wired
    tools = [{"type": "function", "function": {"name": "search", "parameters": {}}}]
    client.post(
        "/v1/chat/completions",
        headers={**AUTH, "X-Nayan-Run": "r-tool"},
        json={"messages": [{"role": "user", "content": "find"}], "tools": tools},
    )
    events = store.get("r-tool").events
    asked = [e for e in events if e.type == "tool_requested"]
    assert asked and asked[0].source == "observed"
    assert "did not run it" in asked[0].data["note"]
    assert not [e for e in events if e.type == "tool_result"], (
        "nayan must not invent a tool execution it never saw"
    )


def test_a_reported_tool_result_is_marked_reported(wired):
    client, store, _ = wired
    client.post(
        "/v1/chat/completions",
        headers={**AUTH, "X-Nayan-Run": "r-rep"},
        json={"messages": [{"role": "user", "content": "hi"}]},
    )
    store.record_event(
        Event(
            id=new_event_id(),
            run_id="r-rep",
            at=time.time(),
            type="tool_result",
            source="reported",
            tool="search",
            data={"result": "ok"},
        )
    )
    results = [e for e in store.get("r-rep").events if e.type == "tool_result"]
    assert results[0].source == "reported"


# -- investigation ----------------------------------------------------------
def test_prompt_flattening_keeps_roles():
    assert (
        prompt_from([{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}])
        == "system: be brief\nuser: hi"
    )


def _seed_call(store, alias="qwen"):
    store.record(
        "r-inv",
        Call(
            id="c1",
            at=time.time(),
            requested_model="auto",
            task="coding",
            decision={"model": alias, "reason": "default"},
            request={
                "messages": [{"role": "user", "content": "hello"}],
                "params": {"temperature": 0.2},
            },
            response={"text": "echo: hello"},
        ),
    )


def test_investigating_without_a_prompt_is_a_clear_error(tmp_path):
    store = RunStore(root=tmp_path)
    store.record(
        "r",
        Call(
            id="c1",
            at=time.time(),
            requested_model=None,
            task=None,
            decision={},
            request={"captured": False},
            response={},
        ),
    )
    with pytest.raises(ValueError, match="no prompt body"):
        investigate_call(store, "r", "c1", "hf:whatever")


def test_investigation_of_a_remote_call_is_labelled_a_reproduction(tmp_path, monkeypatch):
    store = RunStore(root=tmp_path)
    _seed_call(store, alias="qwen")

    class FakeTrace:
        id = "tr_1"
        params = type("P", (), {"temperature": 0.2, "top_p": 1.0, "max_new_tokens": 8})()

        def to_dict(self):
            return {"id": "tr_1"}

    class FakeBackend:
        def run(self, model_id, prompt, params):
            return FakeTrace()

    monkeypatch.setattr("nayan.backends.open_backend", lambda mid: FakeBackend())
    out = investigate_call(store, "r-inv", "c1", "hf:Some/Model", max_new_tokens=8)
    assert out["record"]["kind"] == "reproduction"
    assert out["record"]["differences"]["model"]["original"] == "qwen"
    assert "not the internals" in out["record"]["differences"]["note"]


# -- replay -----------------------------------------------------------------
def test_replay_compares_original_and_new(wired):
    client, store, reg = wired
    client.post(
        "/v1/chat/completions",
        headers={**AUTH, "X-Nayan-Run": "r-rp"},
        json={"messages": [{"role": "user", "content": "same"}]},
    )
    call_id = store.get("r-rp").calls[0].id
    out = replay_call(store, "r-rp", call_id, reg)
    assert out["replayed"]["text"] == "echo: same"
    assert out["identical"] is True


def test_replay_of_an_unregistered_model_says_so(tmp_path, wired):
    _, store, reg = wired
    _seed_call(store, alias="gone")
    with pytest.raises(ValueError, match="no longer registered"):
        replay_call(store, "r-inv", "c1", reg)


# -- regression cases -------------------------------------------------------
def test_regression_cases_can_be_saved_listed_and_deleted(tmp_path):
    store = RegressionStore(path=tmp_path / "cases.json")
    case = store.add(
        name="case one",
        request={"messages": [{"role": "user", "content": "hi"}]},
        expected={"text": "hi", "finish_reason": "stop"},
        model_alias="qwen",
        upstream_model="qwen3:4b",
    )
    assert [c["id"] for c in store.list()] == [case["id"]]
    assert store.get(case["id"])["model_alias"] == "qwen"
    assert store.delete(case["id"]) is True
    assert store.list() == []
    assert store.delete("nope") is False


# -- investigation persistence ---------------------------------------------
def test_a_stored_investigation_is_retrievable_through_the_trace_api(tmp_path, monkeypatch):
    """The id the UI gets must resolve. A trace id that 404s is a broken link."""
    import nayan.server as srv
    from nayan.runs import Call, RunStore as RS
    from fastapi.testclient import TestClient

    store = RS(root=tmp_path / "runs")
    store.record(
        "r-api",
        Call(
            id="c1",
            at=time.time(),
            requested_model="auto",
            task=None,
            decision={"model": "qwen"},
            request={"messages": [{"role": "user", "content": "hi"}], "params": {}},
            response={"text": "hello"},
        ),
    )
    monkeypatch.setattr(srv, "STORE", store)
    monkeypatch.setattr(srv, "TRACE_DIR", tmp_path / "traces")

    class FakeTrace:
        id = "tr_api_1"
        params = type("P", (), {"temperature": 0, "top_p": 1.0, "max_new_tokens": 4})()

        def to_dict(self):
            return {"id": self.id, "model_id": "hf:fake", "tokens": [], "steps": []}

    monkeypatch.setattr(
        "nayan.backends.open_backend",
        lambda mid: type("B", (), {"run": lambda self, m, p, params: FakeTrace()})(),
    )

    client = TestClient(srv.app, base_url="http://localhost")
    client.headers.update({"X-Nayan-Token": srv.app.state.token})
    r = client.post(
        "/api/runs/r-api/calls/c1/investigate", json={"model": "hf:fake", "max_new_tokens": 4}
    )
    assert r.status_code == 200, r.text
    rec = r.json()["record"]
    assert rec["kind"] == "reproduction"
    assert rec["trace_stored"] is True
    assert rec["trace_id"] == "tr_api_1"

    got = client.get(f"/api/traces/{rec['trace_id']}")
    assert got.status_code == 200
    assert got.json()["id"] == "tr_api_1"


def test_a_failed_trace_save_is_reported_not_hidden(tmp_path, monkeypatch):
    store = RunStore(root=tmp_path)
    _seed_call(store)

    class FakeTrace:
        id = "tr_x"
        params = type("P", (), {"temperature": 0, "top_p": 1.0, "max_new_tokens": 4})()

        def to_dict(self):
            return {"id": "tr_x"}

    monkeypatch.setattr(
        "nayan.backends.open_backend",
        lambda mid: type("B", (), {"run": lambda self, m, p, params: FakeTrace()})(),
    )

    def boom(_data):
        raise OSError("disk full")

    out = investigate_call(store, "r-inv", "c1", "hf:fake", save_trace=boom)
    assert out["record"]["trace_stored"] is False
    assert out["record"]["trace_id"] is None, "no id may be offered if nothing was stored"
    assert "disk full" in out["record"]["storage_error"]


def test_without_a_save_hook_nothing_is_claimed_stored(tmp_path, monkeypatch):
    store = RunStore(root=tmp_path)
    _seed_call(store)

    class FakeTrace:
        id = "tr_y"
        params = type("P", (), {"temperature": 0, "top_p": 1.0, "max_new_tokens": 4})()

        def to_dict(self):
            return {"id": "tr_y"}

    monkeypatch.setattr(
        "nayan.backends.open_backend",
        lambda mid: type("B", (), {"run": lambda self, m, p, params: FakeTrace()})(),
    )
    out = investigate_call(store, "r-inv", "c1", "hf:fake")
    assert out["record"]["trace_stored"] is False
    assert out["record"]["trace_id"] is None


# -- lifecycle --------------------------------------------------------------
def test_a_run_has_exactly_one_terminal_event(tmp_path, monkeypatch):
    import nayan.server as srv
    from nayan.runs import RunStore as RS
    from fastapi.testclient import TestClient

    store = RS(root=tmp_path / "runs")
    store.record(
        "r-term",
        Call(
            id="c1",
            at=time.time(),
            requested_model=None,
            task=None,
            decision={},
            request={},
            response={},
        ),
    )
    monkeypatch.setattr(srv, "STORE", store)

    client = TestClient(srv.app, base_url="http://localhost")
    client.headers.update({"X-Nayan-Token": srv.app.state.token})

    first = client.post("/api/runs/r-term/events", json={"type": "run_completed"})
    assert first.status_code == 200
    assert first.json()["source"] == "reported"

    second = client.post("/api/runs/r-term/events", json={"type": "run_failed"})
    assert second.status_code == 409
    assert "already finished" in second.json()["detail"]

    types = [e.type for e in store.get("r-term").events]
    assert types.count("run_completed") == 1 and "run_failed" not in types


def test_the_gateway_does_not_infer_completion(tmp_path, wired):
    """One model response is not the end of an agent's run."""
    client, store, _ = wired
    client.post(
        "/v1/chat/completions",
        headers={**AUTH, "X-Nayan-Run": "r-open"},
        json={"messages": [{"role": "user", "content": "hi"}]},
    )
    types = [e.type for e in store.get("r-open").events]
    assert "run_completed" not in types and "run_failed" not in types


def test_an_unknown_event_type_is_rejected_by_the_api(tmp_path, monkeypatch):
    import nayan.server as srv
    from nayan.runs import RunStore as RS
    from fastapi.testclient import TestClient

    store = RS(root=tmp_path / "runs")
    store.record(
        "r-bad",
        Call(
            id="c1",
            at=time.time(),
            requested_model=None,
            task=None,
            decision={},
            request={},
            response={},
        ),
    )
    monkeypatch.setattr(srv, "STORE", store)
    client = TestClient(srv.app, base_url="http://localhost")
    client.headers.update({"X-Nayan-Token": srv.app.state.token})
    r = client.post("/api/runs/r-bad/events", json={"type": "tool_finished"})
    assert r.status_code == 400


# -- tool confirmation states ----------------------------------------------
def _run_with_tool(tmp_path, call_id="c1"):
    store = RunStore(root=tmp_path)
    store.record(
        "r-t",
        Call(
            id=call_id,
            at=1.0,
            requested_model=None,
            task=None,
            decision={},
            request={},
            response={
                "tool_calls": [
                    {
                        "id": "t1",
                        "type": "function",
                        "function": {"name": "search", "arguments": "{}"},
                    }
                ]
            },
        ),
    )
    store.record_event(
        Event(
            id=new_event_id(),
            run_id="r-t",
            at=1.0,
            type="tool_requested",
            call_id=call_id,
            tool="search",
            data={"calls": [{"function": {"name": "search"}}]},
        )
    )
    return store


def test_a_requested_tool_is_unconfirmed_until_reported(tmp_path):
    store = _run_with_tool(tmp_path)
    s = store.get("r-t").summary()
    assert s["tools_requested"] == 1
    assert s["tools_confirmed"] == 0
    assert s["tools_unconfirmed"] == 1, "a tool nobody reported must not count as done"


def test_a_reported_result_confirms_the_tool(tmp_path):
    store = _run_with_tool(tmp_path)
    store.record_event(
        Event(
            id=new_event_id(),
            run_id="r-t",
            at=2.0,
            type="tool_result",
            source="reported",
            call_id="c1",
            tool="search",
            data={"result": "ok"},
        )
    )
    s = store.get("r-t").summary()
    assert s["tools_confirmed"] == 1 and s["tools_unconfirmed"] == 0


def test_a_reported_failure_is_neither_confirmed_nor_unknown(tmp_path):
    store = _run_with_tool(tmp_path)
    store.record_event(
        Event(
            id=new_event_id(),
            run_id="r-t",
            at=2.0,
            type="tool_failed",
            source="reported",
            call_id="c1",
            tool="search",
            error="timeout",
        )
    )
    s = store.get("r-t").summary()
    assert s["tools_failed"] == 1
    assert s["tools_confirmed"] == 0 and s["tools_unconfirmed"] == 0


def test_a_run_is_not_finished_until_it_says_so(tmp_path):
    store = _run_with_tool(tmp_path)
    assert store.get("r-t").finished is False
    assert store.get("r-t").summary()["finished"] is False
    store.record_event(
        Event(id=new_event_id(), run_id="r-t", at=3.0, type="run_completed", source="reported")
    )
    assert store.get("r-t").summary()["finished"] is True


def test_two_tool_calls_one_confirmed(tmp_path):
    store = RunStore(root=tmp_path)
    store.record(
        "r-two",
        Call(
            id="c1", at=1.0, requested_model=None, task=None, decision={}, request={}, response={}
        ),
    )
    store.record_event(
        Event(
            id=new_event_id(),
            run_id="r-two",
            at=1.0,
            type="tool_requested",
            call_id="c1",
            data={"calls": [{"function": {"name": "search"}}, {"function": {"name": "calc"}}]},
        )
    )
    store.record_event(
        Event(
            id=new_event_id(),
            run_id="r-two",
            at=2.0,
            type="tool_result",
            source="reported",
            call_id="c1",
            tool="search",
            data={"result": "ok"},
        )
    )
    s = store.get("r-two").summary()
    assert (s["tools_requested"], s["tools_confirmed"], s["tools_unconfirmed"]) == (2, 1, 1)


# -- retention and capture are configurable --------------------------------
def test_retention_and_capture_can_be_set_from_the_environment(monkeypatch):
    import importlib
    import nayan.server as srv

    monkeypatch.setenv("NAYAN_CAPTURE_BODIES", "0")
    monkeypatch.setenv("NAYAN_RETENTION_DAYS", "1")
    store = srv._store_from_env()
    assert store.capture_bodies is False
    assert store.retention_days == 1


# -- requested / executed / observed ---------------------------------------
def test_the_next_request_shows_the_result_was_observed_not_executed(wired):
    client, store, _ = wired
    tools = [{"type": "function", "function": {"name": "search", "parameters": {}}}]
    client.post(
        "/v1/chat/completions",
        headers={**AUTH, "X-Nayan-Run": "r-obs"},
        json={"messages": [{"role": "user", "content": "find"}], "tools": tools},
    )
    call = store.get("r-obs").calls[0]
    tool_call = call.response["tool_calls"][0]

    client.post(
        "/v1/chat/completions",
        headers={**AUTH, "X-Nayan-Run": "r-obs"},
        json={
            "messages": [
                {"role": "user", "content": "find"},
                {"role": "assistant", "content": None, "tool_calls": [tool_call]},
                {"role": "tool", "tool_call_id": tool_call["id"], "content": "docs found"},
            ]
        },
    )

    events = store.get("r-obs").events
    observed = [e for e in events if e.type == "tool_observed"]
    assert observed and observed[0].data["tool_call_id"] == tool_call["id"]
    assert observed[0].source == "observed"
    assert "not observed running" in observed[0].data["note"]

    s = store.get("r-obs").summary()
    assert s["tools_observed"] == 1
    assert s["tools_confirmed"] == 0, "being told a result is not the same as the tool running"
    assert s["tools_unconfirmed"] == 0, "observed is not unconfirmed either"


def test_observed_and_executed_are_separate_facts(tmp_path):
    store = _run_with_tool(tmp_path)  # requested only
    assert store.get("r-t").tool_states()[0]["state"] == "unconfirmed"

    store.record_event(
        Event(
            id=new_event_id(),
            run_id="r-t",
            at=2.0,
            type="tool_observed",
            call_id="c1",
            tool="search",
            data={"tool_call_id": "t1", "chars": 4},
        )
    )
    st = store.get("r-t").tool_states()[0]
    assert st["state"] == "observed" and st["executed"] is False

    store.record_event(
        Event(
            id=new_event_id(),
            run_id="r-t",
            at=3.0,
            type="tool_executed",
            source="reported",
            call_id="c1",
            tool="search",
            data={"tool_call_id": "t1", "status": "ok"},
        )
    )
    st = store.get("r-t").tool_states()[0]
    assert st["state"] == "executed" and st["executed"] is True and st["observed"] is True
    s = store.get("r-t").summary()
    assert (s["tools_requested"], s["tools_confirmed"], s["tools_observed"]) == (1, 1, 1)


def test_the_old_tool_result_type_still_counts_as_executed(tmp_path):
    store = _run_with_tool(tmp_path)
    store.record_event(
        Event(
            id=new_event_id(),
            run_id="r-t",
            at=2.0,
            type="tool_result",
            source="reported",
            call_id="c1",
            tool="search",
            data={},
        )
    )
    assert store.get("r-t").tool_states()[0]["state"] == "executed"


def test_the_run_list_reports_the_same_summary_as_the_run_itself(tmp_path):
    """list() once built the Run without its events, so every tool count read 0."""
    store = _run_with_tool(tmp_path)
    store.record_event(
        Event(
            id=new_event_id(),
            run_id="r-t",
            at=2.0,
            type="tool_observed",
            call_id="c1",
            tool="search",
            data={"tool_call_id": "t1"},
        )
    )
    listed = store.list()[0]
    full = store.get("r-t").summary()
    for key in (
        "events",
        "tools_requested",
        "tools_confirmed",
        "tools_observed",
        "tools_unconfirmed",
    ):
        assert listed[key] == full[key], key
    assert listed["tools_observed"] == 1 and listed["tools_requested"] == 1


# -- fallback window --------------------------------------------------------
def _fb_call(i, at, served, chosen="qwen"):
    return Call(
        id=f"c{i}",
        at=at,
        requested_model="auto",
        task=None,
        decision={"model": chosen, "reason": "default"},
        request={},
        response={},
        fallback_used=served,
        served_by=served,
    )


def test_a_run_with_no_fallback_has_no_window(tmp_path):
    store = RunStore(root=tmp_path)
    store.record(
        "r-ok",
        Call(
            id="c1",
            at=1.0,
            requested_model=None,
            task=None,
            decision={"model": "qwen"},
            request={},
            response={},
            served_by="qwen",
        ),
    )
    assert store.get("r-ok").fallback_window() is None
    assert store.get("r-ok").summary()["fallback_calls"] == 0


def test_the_fallback_window_measures_time_on_the_wrong_model(tmp_path):
    store = RunStore(root=tmp_path)
    store.record("r-fb", _fb_call(1, 100.0, "backup"))
    store.record("r-fb", _fb_call(2, 130.0, "backup"))
    store.record("r-fb", _fb_call(3, 160.0, "backup"))
    w = store.get("r-fb").fallback_window()
    assert w["calls"] == 3 and w["of"] == 3
    assert w["seconds"] == 60.0
    assert w["still_on_fallback"] is True
    assert w["models"] == ["backup"] and w["intended"] == ["qwen"]


def test_the_window_stops_when_the_run_recovers(tmp_path):
    store = RunStore(root=tmp_path)
    store.record("r-rec", _fb_call(1, 100.0, "backup"))
    store.record("r-rec", _fb_call(2, 140.0, "backup"))
    store.record(
        "r-rec",
        Call(
            id="c3",
            at=200.0,
            requested_model=None,
            task=None,
            decision={"model": "qwen"},
            request={},
            response={},
            served_by="qwen",
        ),
    )
    w = store.get("r-rec").fallback_window()
    assert w["calls"] == 2 and w["of"] == 3
    assert w["seconds"] == 40.0, "the window ends when the run stops using the fallback"
    assert w["still_on_fallback"] is False


def test_the_summary_carries_the_fallback_facts(tmp_path):
    store = RunStore(root=tmp_path)
    store.record("r-s", _fb_call(1, 100.0, "backup"))
    s = store.list()[0]
    assert s["fallback_calls"] == 1
    assert s["fallback_seconds"] == 0.0 or s["fallback_seconds"] >= 0
    assert s["fallback_models"] == ["backup"] and s["fallback_intended"] == ["qwen"]
