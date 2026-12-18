"""The HTTP surface the dashboard talks to."""

import json

import pytest
from fastapi.testclient import TestClient

from nayan.server import app


@pytest.fixture(scope="module")
def client():
    """A client that talks to the app the way the dashboard does."""
    c = TestClient(app, base_url="http://localhost")
    c.headers.update({"X-Nayan-Token": app.state.token})
    return c


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["name"] == "nayan"
    assert body["version"]
    assert any(c["feature"] == "Attention per head" for c in body["capabilities"])


def test_index_is_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "nayan" in r.text


def test_static_assets_are_served(client):
    for asset in ("/app.js", "/styles.css"):
        r = client.get(asset)
        assert r.status_code == 200, asset
        assert len(r.text) > 1000


def test_model_card_from_a_gguf(client, tiny_model_id):
    r = client.get("/api/models/card", params={"model": tiny_model_id})
    assert r.status_code == 200
    card = r.json()["card"]
    assert card["architecture"] == "llama"
    assert card["n_layers"] == 5
    assert card["vocab_size"] == 512


def test_tokenize_returns_ids_and_bytes(client, tiny_model_id):
    r = client.post("/api/tokenize", json={"model": tiny_model_id, "text": "Lily saw a bird."})
    assert r.status_code == 200
    body = r.json()
    assert body["n_tokens"] > 0
    assert body["n_chars"] == len("Lily saw a bird.")
    assert all("id" in t and "bytes" in t for t in body["tokens"])
    rebuilt = "".join(t["text"] for t in body["tokens"])
    assert rebuilt.strip() == "Lily saw a bird."


def test_memory_endpoint_matches_the_formula(client, tiny_model_id):
    r = client.get("/api/memory", params={"model": tiny_model_id, "tokens": 512})
    assert r.status_code == 200
    mem = r.json()
    assert mem["kv_bytes"] == mem["kv_bytes_per_token"] * 512
    assert mem["weights_bytes"] > 0
    assert len(mem["curve"]) == 6
    assert mem["curve"][-1]["tokens"] > mem["curve"][0]["tokens"]
    assert "layers" in mem["formula"]


def test_memory_endpoint_rejects_unknown_model(client):
    r = client.get("/api/memory", params={"model": "gguf:/does/not/exist.gguf"})
    assert r.status_code in (400, 404, 500)


def test_models_endpoint_lists_something(client):
    r = client.get("/api/models")
    assert r.status_code == 200
    body = r.json()
    assert "models" in body and "servers" in body and "totals" in body


def test_weights_map(client, tiny_model_id):
    r = client.get("/api/weights/map", params={"model": tiny_model_id})
    assert r.status_code == 200
    body = r.json()
    assert body["n_layers"] == 5
    assert [t["role"] for t in body["way_in"]] == ["embedding"]
    assert body["totals"]["decodable_tensors"] == body["totals"]["tensor_count"]


def test_weights_tensor_returns_real_numbers(client, tiny_model_id):
    r = client.get(
        "/api/weights/tensor",
        params={"model": tiny_model_id, "name": "blk.0.attn_q.weight", "rows": 2, "cols": 3},
    )
    assert r.status_code == 200
    d = r.json()
    assert d["dtype"] == "F32"
    assert len(d["values"]) == 2 and len(d["values"][0]) == 3
    assert d["row_ids"] == [0, 1] and d["col_ids"] == [0, 1, 2]
    assert d["stats"]["bits_per_weight"] == 32.0
    assert d["describe"]


def test_weights_tail_window(client, tiny_model_id):
    r = client.get(
        "/api/weights/tensor",
        params={
            "model": tiny_model_id,
            "name": "blk.0.attn_q.weight",
            "rows": 2,
            "cols": 2,
            "tail": "true",
        },
    )
    d = r.json()
    assert d["row_ids"] == [62, 63] and d["col_ids"] == [62, 63]


def test_weights_token_embedding(client, tiny_model_id):
    r = client.get("/api/weights/token", params={"model": tiny_model_id, "token_id": 5})
    assert r.status_code == 200
    d = r.json()
    assert d["token_id"] == 5
    assert d["dim"] == 64  # the vector width
    assert d["vocab_size"] == 512  # one row per token
    assert len(d["values"]) == 64  # limit=64 covers the whole 64-wide row


def test_weights_reject_a_hf_model(client):
    r = client.get("/api/weights/map", params={"model": "hf:org/name"})
    assert r.status_code == 400


def test_unknown_trace_is_404(client):
    assert client.get("/api/traces/doesnotexist").status_code == 404


def test_path_traversal_is_blocked(client):
    assert client.get("/../pyproject.toml").status_code == 404


def test_run_rejects_unknown_model(client):
    r = client.post("/api/run", json={"model": "gguf:/nope.gguf", "prompt": "hi", "params": {}})
    assert r.status_code in (400, 500)
