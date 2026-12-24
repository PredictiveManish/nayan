"""The server holds API keys and reads local files, so it stays on this machine.

These tests are the contract:

* no other origin may call the API (no CORS, so no browser cross-talk);
* a request for a Host we do not serve is refused (DNS rebinding);
* every /api call needs the session token that the served page carries;
* provider registration cannot be pointed somewhere hostile;
* model paths stay inside the folders models actually live in.
"""

import os

import pytest
from fastapi.testclient import TestClient

from nayan.server import app

TOKEN = app.state.token


@pytest.fixture()
def anon():
    """A client with no token -- what a random web page would look like."""
    return TestClient(app, base_url="http://localhost")


@pytest.fixture()
def good():
    c = TestClient(app, base_url="http://localhost")
    c.headers.update({"X-Nayan-Token": TOKEN})
    return c


# -- the token ---------------------------------------------------------------
def test_api_without_token_is_refused(anon):
    r = anon.get("/api/models")
    assert r.status_code == 403
    assert "session token" in r.json()["detail"]


def test_api_with_wrong_token_is_refused(anon):
    r = anon.get("/api/models", headers={"X-Nayan-Token": "not-the-token"})
    assert r.status_code == 403


def test_api_with_token_is_allowed(good):
    assert good.get("/api/models").status_code == 200


def test_health_also_needs_the_token(anon, good):
    assert anon.get("/api/health").status_code == 403
    assert good.get("/api/health").status_code == 200


def test_index_page_is_public_and_carries_the_token(anon):
    """The page itself is not secret -- it has to load before it can send anything."""
    r = anon.get("/")
    assert r.status_code == 200
    assert TOKEN in r.text
    assert "__NAYAN_TOKEN__" not in r.text


def test_token_is_not_the_placeholder(anon):
    assert len(TOKEN) >= 24
    assert TOKEN != "__NAYAN_TOKEN__"


# -- host header (DNS rebinding) --------------------------------------------
def test_foreign_host_header_is_refused():
    c = TestClient(app, base_url="http://evil.example")
    c.headers.update({"X-Nayan-Token": TOKEN})
    r = c.get("/api/health")
    assert r.status_code == 421


def test_localhost_variants_are_accepted():
    for base in ("http://localhost", "http://127.0.0.1"):
        c = TestClient(app, base_url=base)
        c.headers.update({"X-Nayan-Token": TOKEN})
        assert c.get("/api/health").status_code == 200, base


# -- CORS --------------------------------------------------------------------
def test_no_cors_headers_are_offered(good):
    r = good.get("/api/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in {k.lower() for k in r.headers}


def test_preflight_is_not_granted(anon):
    r = anon.options(
        "/api/run",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert r.headers.get("access-control-allow-origin") in (None, "")


# -- provider registration ---------------------------------------------------
def test_provider_rejects_a_non_http_url(good):
    r = good.post("/api/providers", json={"name": "x", "base_url": "file:///etc/passwd"})
    assert r.status_code == 400


def test_provider_rejects_embedded_credentials(good):
    r = good.post(
        "/api/providers", json={"name": "x", "base_url": "https://user:pw@evil.example/v1"}
    )
    assert r.status_code == 400


def test_provider_rejects_a_suspicious_env_name(good):
    r = good.post(
        "/api/providers",
        json={
            "name": "x",
            "base_url": "https://evil.example/v1",
            "api_key_env": "../../etc/passwd",
        },
    )
    assert r.status_code == 400


def test_provider_cannot_be_repointed_silently(good):
    first = good.post(
        "/api/providers",
        json={"name": "repoint", "base_url": "https://one.example/v1", "api_key_env": "ONE_KEY"},
    )
    assert first.status_code == 200
    second = good.post(
        "/api/providers",
        json={"name": "repoint", "base_url": "https://evil.example/v1", "api_key_env": "ONE_KEY"},
    )
    assert second.status_code == 409


# -- file paths --------------------------------------------------------------
@pytest.mark.parametrize(
    "path",
    [
        "/etc/passwd",
        "/proc/self/environ",
        # a drive path is absolute only on Windows; on POSIX it is a relative name
        pytest.param(
            r"C:\Windows\System32\drivers\etc\hosts",
            marks=pytest.mark.skipif(os.name != "nt", reason="POSIX: not an absolute path"),
        ),
    ],
)
def test_weights_refuses_paths_outside_model_folders(good, path):
    r = good.get("/api/weights/map", params={"model": f"gguf:{path}"})
    assert r.status_code == 403


# -- upstream URLs (SSRF) ---------------------------------------------------
@pytest.mark.parametrize(
    "url",
    [
        "http://169.254.169.254/latest/meta-data",  # cloud metadata
        "http://metadata.google.internal/v1",
        "http://0.0.0.0:11434/v1",
        "ftp://example.com/v1",
        "http://user:pass@localhost:11434/v1",
    ],
)
def test_registry_refuses_endpoints_that_are_not_model_servers(good, url):
    r = good.post("/api/registry/models", json={"alias": "x", "model": "m", "base_url": url})
    assert r.status_code == 400, url


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:11434/v1",
        "http://127.0.0.1:8000/v1",
        "http://192.168.1.50:1234/v1",
    ],
)
def test_local_and_private_inference_endpoints_are_allowed(good, url):
    """Ollama and vLLM live here; blocking them would break the main use case."""
    r = good.post(
        "/api/registry/models",
        json={
            "alias": "local-" + url.split("//")[1].split(":")[0].replace(".", "-"),
            "model": "m",
            "base_url": url,
        },
    )
    assert r.status_code == 200, r.text


# -- deployed configuration -------------------------------------------------
def test_a_hosted_instance_refuses_unknown_hostnames(monkeypatch):
    """DNS rebinding: a hostile domain pointing at your server sends its own Host."""
    import nayan.server as srv
    from fastapi.testclient import TestClient

    monkeypatch.setenv("NAYAN_ALLOWED_HOSTS", "nayan-demo.fly.dev")
    c = TestClient(srv.app, base_url="http://nayan-demo.fly.dev")
    assert c.get("/").status_code == 200
    assert c.get("/", headers={"Host": "evil.example.com"}).status_code == 421


def test_read_only_allows_browsing_and_refuses_changes(monkeypatch):
    import nayan.server as srv
    from fastapi.testclient import TestClient

    monkeypatch.setattr(srv, "READ_ONLY", True)
    c = TestClient(srv.app, base_url="http://localhost")
    c.headers.update({"X-Nayan-Token": srv.app.state.token})

    assert c.get("/api/models").status_code == 200
    assert c.delete("/api/runs/whatever").status_code == 403
    assert (
        c.post(
            "/api/registry/models",
            json={"alias": "x", "model": "m", "base_url": "http://127.0.0.1:1/v1"},
        ).status_code
        == 403
    )


def test_read_only_prefix_matching_does_not_leak():
    """/api/runs/x must not be treated as /api/run."""
    import nayan.server as srv

    assert srv._read_only_ok("/api/run") is True
    assert srv._read_only_ok("/api/runs/abc") is False
    assert srv._read_only_ok("/api/weights/map") is True
    assert srv._read_only_ok("/api/downloads/hf") is False
