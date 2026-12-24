"""nayan.server -- the local API and dashboard.

Everything is served from this process on 127.0.0.1. No telemetry, no external
assets, no CDN: the page works with the network unplugged.

Endpoints are grouped by what they answer:

    /api/models          what is on this machine
    /api/tokenize        how a string becomes token ids
    /api/run             one inference, fully instrumented
    /api/run/stream      the same, streamed as server-sent events
    /api/memory          where the bytes go, at any context length
    /api/downloads       pull a model from the Hub or Ollama
    /api/providers       cloud endpoints you have configured
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import re
import secrets
import time
import urllib.parse
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from starlette.middleware.base import BaseHTTPMiddleware
from pydantic import BaseModel, Field

from . import __version__, config as cfg, discovery, downloads, weights as weights_mod
from .gateway import install as install_gateway
from .registry import REGISTRY_PATH, Registry
from .routing import Policy, Rule
from .runs import Event, RunStore, new_event_id
from .investigate import (
    RegressionStore,
    investigate_call,
    replay_call,
    run_case as run_regression_case,
)
from .interp import ExperimentStore, activation_patch
from .backends import (
    BackendError,
    RunParams,
    backend_for,
    capabilities_table,
    list_backends,
    open_backend,
)
from .gguf import GGUFError, read_gguf
from .memory import from_card, human

WEB_DIR = Path(__file__).parent / "web"
TRACE_DIR = Path(os.environ.get("NAYAN_HOME", "~/.nayan")).expanduser() / "traces"
MAX_TRACES = 200

app = FastAPI(
    title="nayan", version=__version__, description="See every number inside a language model."
)

# ---------------------------------------------------------------------------
# Gateway state: the endpoints agents may call, the routing policy, and the
# record of what came through. All three live in ~/.nayan.
# ---------------------------------------------------------------------------
REGISTRY = Registry.load()


def _store_from_env() -> RunStore:
    """Retention and body capture are the two settings a careful user changes
    first, so they are readable from the environment rather than only in code."""
    capture = os.environ.get("NAYAN_CAPTURE_BODIES", "1").lower() not in ("0", "false", "no")
    try:
        days = int(os.environ.get("NAYAN_RETENTION_DAYS", "7"))
    except ValueError:
        days = 7
    return RunStore(capture_bodies=capture, retention_days=days)


STORE = _store_from_env()
CASES = RegressionStore()
EXPERIMENTS = ExperimentStore()
if REGISTRY.gateway_key:
    app.state.gateway_key = REGISTRY.gateway_key


def _load_policy() -> Policy:
    path = REGISTRY_PATH.with_name("routing.json")
    if path.is_file():
        try:
            return Policy.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    return Policy()


POLICY = _load_policy()


def _save_policy() -> None:
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.with_name("routing.json").write_text(
        json.dumps(POLICY.to_dict(), indent=2), encoding="utf-8"
    )


def enable_gateway() -> str:
    """Turn the gateway on and return the key an agent should use."""
    if not REGISTRY.gateway_key:
        REGISTRY.gateway_key = "nayan-" + secrets.token_urlsafe(24)
        REGISTRY.save()
    app.state.gateway_key = REGISTRY.gateway_key
    install_gateway(app, REGISTRY, POLICY, STORE, REGISTRY.gateway_key)
    return REGISTRY.gateway_key


# ---------------------------------------------------------------------------
# Security
#
# This server can read local model files and hold cloud API keys, so it is not a
# public web service. Three things keep it to the machine it runs on:
#
#   1. no CORS at all -- the page is served from the same origin, so no other
#      origin may call the API;
#   2. a Host-header allowlist, which defeats DNS rebinding (a hostile domain
#      resolving to 127.0.0.1 would arrive with its own Host);
#   3. a per-session token, injected into the served page and required on every
#      /api/* call, so a page you happen to visit cannot drive this one.
# ---------------------------------------------------------------------------
SESSION_TOKEN = secrets.token_urlsafe(24)
app.state.token = SESSION_TOKEN

_TOKEN_HEADER = "x-nayan-token"
_ENV_NAME = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")


def _allowed_hosts() -> set[str]:
    hosts = {"localhost", "127.0.0.1", "[::1]", "::1"}
    extra = os.environ.get("NAYAN_ALLOWED_HOSTS", "")
    for h in extra.split(","):
        h = h.strip().lower()
        if h:
            hosts.add(h)
    return hosts


#: in a public demo, browsing is fine and changing things is not
READ_ONLY = os.environ.get("NAYAN_READ_ONLY", "").lower() in ("1", "true", "yes")
_READ_ONLY_ALLOWED = (
    "/api/run",
    "/api/run/stream",
    "/api/tokenize",
    "/api/models/card",
    "/api/weights",
    "/api/search",
)


def _read_only_ok(path: str) -> bool:
    """Match on path segments, not raw prefixes.

    `/api/runs/x`.startswith("/api/run") is True, which would let a DELETE
    through -- so a prefix only counts when it ends at a segment boundary.
    """
    return any(path == a or path.startswith(a + "/") for a in _READ_ONLY_ALLOWED)


class Guard(BaseHTTPMiddleware):
    """Host check + session token, applied before any route runs."""

    async def dispatch(self, request: Request, call_next):
        host = request.headers.get("host", "")
        if host.startswith("["):  # [::1]:8765
            hostname = host.split("]")[0] + "]"
        else:
            hostname = host.rsplit(":", 1)[0] if ":" in host else host
        if hostname.lower() not in _allowed_hosts():
            return JSONResponse({"detail": f"host {hostname!r} is not allowed"}, status_code=421)

        if request.url.path.startswith("/api/"):
            # header only: a token in the URL ends up in logs and history
            supplied = request.headers.get(_TOKEN_HEADER, "")
            if not secrets.compare_digest(supplied, SESSION_TOKEN):
                return JSONResponse(
                    {"detail": "missing or wrong session token; reload the dashboard"},
                    status_code=403,
                )

        # a hosted demo is for looking, not for downloading models or deleting
        # anything -- the write routes are refused before they can be reached
        if READ_ONLY and request.method in ("POST", "DELETE", "PUT", "PATCH"):
            if not _read_only_ok(request.url.path):
                return JSONResponse(
                    {"detail": "this deployment is read-only"},
                    status_code=403,
                )
        return await call_next(request)


app.add_middleware(Guard)

_CARD_CACHE: dict[str, dict] = {}
_WEIGHTS: dict[str, "weights_mod.WeightsFile"] = {}
_MAX_WEIGHTS = 3


# ---------------------------------------------------------------------------
# request models
# ---------------------------------------------------------------------------
class TokenizeRequest(BaseModel):
    model: str
    text: str


class RunRequest(BaseModel):
    model: str
    prompt: str
    params: dict = Field(default_factory=dict)


class HFDownload(BaseModel):
    repo: str
    quant: str = "q4_k_m"
    gguf_only: bool = False


class OllamaDownload(BaseModel):
    name: str


class ProviderRequest(BaseModel):
    name: str
    base_url: str
    api_key_env: str = ""


# ---------------------------------------------------------------------------
# basics
# ---------------------------------------------------------------------------
def _deep_available() -> bool:
    """Check whether torch + transformers are installed without importing torch."""
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("transformers") is not None
    )


@app.get("/api/health")
def health() -> dict:
    return {
        "name": "nayan",
        "version": __version__,
        "time": time.time(),
        "python": os.sys.version.split()[0],
        "deep_available": _deep_available(),
        "capabilities": capabilities_table(),
    }


@app.get("/api/backends")
def backends() -> dict:
    return {"backends": list_backends(probe=True)}


# ---------------------------------------------------------------------------
# discovery
# ---------------------------------------------------------------------------
@app.get("/api/models")
def models(rescan: bool = False, servers: bool = True) -> dict:
    if rescan:
        _CARD_CACHE.clear()
    return discovery.scan_all(include_servers=servers)


@app.get("/api/models/card")
def model_card(model: str) -> dict:
    """Architecture, tokenizer family and memory, without loading the model."""
    if model in _CARD_CACHE:
        return _CARD_CACHE[model]
    out: dict[str, Any] = {"id": model}
    try:
        if model.startswith("gguf:") or model.startswith("ollama:"):
            path = model.split(":", 1)[1] if model.startswith("gguf:") else None
            if path is None:
                from .discovery import ollama_blob_for

                blob = ollama_blob_for(model.split(":", 1)[1])
                path = str(blob) if blob else None
            if path is None:
                raise HTTPException(404, "model file not found on disk")
            card, _ = read_gguf(path, with_tokenizer=False)
            out["card"] = card.to_dict()
            out["source"] = "gguf"
        else:
            be = open_backend(backend_for(model))
            out["card"] = be.describe(model)
            out["source"] = be.name
    except (GGUFError, BackendError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, f"model file not found: {exc.filename}") from exc
    except Exception as exc:
        raise HTTPException(400, f"{type(exc).__name__}: {exc}") from exc
    _CARD_CACHE[model] = out
    return out


# ---------------------------------------------------------------------------
# tokenise
# ---------------------------------------------------------------------------
@app.post("/api/tokenize")
def tokenize(req: TokenizeRequest) -> dict:
    try:
        be = open_backend(backend_for(req.model))
        toks = be.tokenize(req.model, req.text)
    except BackendError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, f"{type(exc).__name__}: {exc}") from exc
    return {
        "model": req.model,
        "backend": be.name,
        "text": req.text,
        "n_tokens": len(toks),
        "n_chars": len(req.text),
        "chars_per_token": round(len(req.text) / max(len(toks), 1), 2),
        "tokens": [t.to_dict() for t in toks],
    }


# ---------------------------------------------------------------------------
# memory
# ---------------------------------------------------------------------------
@app.get("/api/memory")
def memory(model: str, tokens: int = Query(0, ge=0), kv_dtype: str = "fp16") -> dict:
    card = model_card(model).get("card", {})
    seq = tokens or int(card.get("context_length") or 4096)
    try:
        rep = from_card(card, seq, kv_dtype)
    except Exception as exc:
        raise HTTPException(400, f"cannot compute memory for {model}: {exc}") from exc
    curve = []
    ctx = int(card.get("context_length") or seq)
    for frac in (0.0625, 0.125, 0.25, 0.5, 0.75, 1.0):
        n = max(1, int(ctx * frac))
        r = from_card(card, n, kv_dtype)
        curve.append({"tokens": n, "kv_bytes": r.kv_bytes, "total_bytes": r.total_bytes})
    out = rep.to_dict()
    out["curve"] = curve
    out["human"]["kv_at_ctx"] = human(from_card(card, ctx, kv_dtype).kv_bytes)
    return out


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
def _prepare(req: RunRequest):
    kind = backend_for(req.model)
    be = open_backend(kind)
    params = RunParams.from_dict(req.params)
    return be, params


@app.post("/api/run")
def run(req: RunRequest) -> dict:
    be, params = _prepare(req)
    try:
        trace = be.run(req.model, req.prompt, params)
    except BackendError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, f"{type(exc).__name__}: {exc}") from exc
    _save_trace(trace.to_dict())
    return trace.to_dict()


@app.post("/api/run/stream")
async def run_stream(req: RunRequest) -> StreamingResponse:
    """Same run, but every decision is pushed to the browser as it happens."""
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def on_event(kind: str, payload: dict) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, {"kind": kind, **payload})

    async def worker() -> None:
        try:
            be, params = _prepare(req)
            trace = await asyncio.to_thread(be.run, req.model, req.prompt, params, on_event)
            data = trace.to_dict()
            _save_trace(data)
            await queue.put({"kind": "trace", "trace": data})
        except Exception as exc:
            await queue.put({"kind": "error", "message": f"{type(exc).__name__}: {exc}"})
        finally:
            await queue.put(None)

    task = asyncio.create_task(worker())

    async def gen():
        try:
            while True:
                ev = await queue.get()
                if ev is None:
                    break
                yield f"data: {json.dumps(ev, default=str)}\n\n"
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _save_trace(data: dict) -> None:
    try:
        TRACE_DIR.mkdir(parents=True, exist_ok=True)
        path = TRACE_DIR / f"{data['id']}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        old = sorted(TRACE_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime)
        for p in old[:-MAX_TRACES]:
            p.unlink(missing_ok=True)
    except Exception:
        pass


@app.get("/api/traces")
def traces(limit: int = 25) -> dict:
    if not TRACE_DIR.is_dir():
        return {"traces": []}
    out = []
    for path in sorted(TRACE_DIR.glob("*.json"), key=lambda p: -p.stat().st_mtime)[:limit]:
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out.append(
            {
                "id": d.get("id"),
                "model": d.get("model_name"),
                "backend": d.get("backend"),
                "prompt": (d.get("prompt") or "")[:120],
                "output": (d.get("output_text") or "")[:120],
                "created_at": d.get("created_at"),
                "steps": len(d.get("steps") or []),
                "prefill_ms": (d.get("prefill") or {}).get("duration_ms"),
            }
        )
    return {"traces": out}


@app.get("/api/traces/{trace_id}")
def trace_detail(trace_id: str) -> dict:
    path = TRACE_DIR / f"{trace_id}.json"
    if not path.is_file():
        raise HTTPException(404, "no such trace")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# downloads
# ---------------------------------------------------------------------------
@app.get("/api/downloads")
def downloads_list() -> dict:
    return {"jobs": downloads.list_jobs()}


@app.post("/api/downloads/hf")
def downloads_hf(req: HFDownload) -> dict:
    job = downloads.download_hf(req.repo, quant=req.quant, prefer_gguf=req.gguf_only)
    return job.to_dict()


@app.post("/api/downloads/ollama")
def downloads_ollama(req: OllamaDownload) -> dict:
    job = downloads.download_ollama(req.name)
    return job.to_dict()


@app.delete("/api/downloads/{job_id}")
def downloads_cancel(job_id: str) -> dict:
    return {"cancelled": downloads.cancel(job_id)}


@app.get("/api/search")
def search(q: str, gguf_only: bool = False, limit: int = 15) -> dict:
    try:
        return {"results": downloads.search_hf(q, limit=limit, gguf_only=gguf_only)}
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc


# ---------------------------------------------------------------------------
# providers
# ---------------------------------------------------------------------------
@app.get("/api/providers")
def providers() -> dict:
    return {"providers": cfg.masked_providers()}


@app.post("/api/providers")
def add_provider(req: ProviderRequest) -> dict:
    """Register an OpenAI-compatible endpoint.

    Every field here ends up deciding where a secret is sent, so each one is
    checked: the URL must be plain http(s) with no embedded credentials, the
    environment variable name must look like one, and an existing provider
    cannot be quietly re-pointed somewhere else.
    """
    url = req.base_url.strip()
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise HTTPException(400, "base_url must be an http:// or https:// address")
    if parts.username or parts.password:
        raise HTTPException(400, "base_url must not contain credentials")
    if req.api_key_env and not _ENV_NAME.match(req.api_key_env):
        raise HTTPException(400, "api_key_env must look like OPENAI_API_KEY")
    existing = cfg.provider(req.name)
    if existing and existing.get("base_url") and existing["base_url"] != url:
        raise HTTPException(
            409,
            f"{req.name} already points at {existing['base_url']}; remove it first "
            "before pointing it somewhere else",
        )
    cfg.add_provider(req.name, url, req.api_key_env)
    return {"providers": cfg.masked_providers()}


# ---------------------------------------------------------------------------
# weights: the numbers inside the file
# ---------------------------------------------------------------------------
def _model_roots() -> list[Path]:
    """Directories a model file may be read from."""
    # not the whole home directory: only places models actually live
    roots = [Path.cwd(), discovery.hf_cache_root(), discovery.ollama_root()]
    for d in discovery.DEFAULT_SCAN_DIRS:
        roots.append(Path(os.path.expanduser(d)))
    for d in os.environ.get("NAYAN_ALLOWED_PATHS", "").split(os.pathsep):
        if d.strip():
            roots.append(Path(os.path.expanduser(d)))
    return roots


def _within_a_model_dir(path: Path) -> bool:
    try:
        resolved = path.resolve()
    except OSError:
        return False
    for root in _model_roots():
        try:
            resolved.relative_to(root.resolve())
            return True
        except (ValueError, OSError):
            continue
    return False


def weights_path(model: str) -> str:
    """Resolve a model id to the GGUF file behind it."""
    if model.startswith("gguf:"):
        path = model[len("gguf:") :]
    elif model.startswith("ollama:"):
        blob = discovery.ollama_blob_for(model.split(":", 1)[1])
        if blob is None:
            raise HTTPException(404, "the GGUF blob for this Ollama model is not on disk")
        path = str(blob)
    else:
        raise HTTPException(400, "weights are readable only for gguf: and ollama: models")
    path = os.path.expandvars(os.path.expanduser(path))
    target = Path(path)
    if not _within_a_model_dir(target):
        raise HTTPException(403, "that path is outside the model folders nayan reads")
    if not target.is_file():
        raise HTTPException(404, f"no such file: {path}")
    return path


def weights_file(model: str) -> "weights_mod.WeightsFile":
    path = weights_path(model)
    if path in _WEIGHTS:
        return _WEIGHTS[path]
    try:
        wf = weights_mod.WeightsFile(path)
    except Exception as exc:
        raise HTTPException(400, f"could not open {path}: {type(exc).__name__}: {exc}") from exc
    if len(_WEIGHTS) >= _MAX_WEIGHTS:
        old_key = next(iter(_WEIGHTS))
        try:
            _WEIGHTS.pop(old_key).close()
        except Exception:
            _WEIGHTS.pop(old_key, None)
    _WEIGHTS[path] = wf
    return wf


@app.get("/api/weights/map")
def weights_map(model: str) -> dict:
    """The model as a structure: way in, every block, way out."""
    return weights_file(model).map()


@app.get("/api/weights/tensor")
def weights_tensor(
    model: str,
    name: str,
    row0: int = 0,
    col0: int = 0,
    rows: int = Query(8, ge=1, le=64),
    cols: int = Query(12, ge=1, le=64),
    tail: bool = False,
    stats: bool = True,
) -> dict:
    """A real window of one table, decoded from the file."""
    wf = weights_file(model)
    try:
        win = wf.read(name, row0=row0, col0=col0, nrows=rows, ncols=cols, tail=tail)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    out = win.to_dict()
    out["describe"] = weights_mod.describe_tensor(name, win.cols)
    if stats:
        try:
            out["stats"] = wf.stats(name)
        except Exception:
            out["stats"] = None
    return out


@app.get("/api/weights/token")
def weights_token(model: str, token_id: int = Query(..., ge=0), limit: int = 64) -> dict:
    """The embedding row a token id actually owns, decoded from the file."""
    wf = weights_file(model)
    names = [t.name for t in wf.tensors() if "token_embd" in t.name or t.name == "wte.weight"]
    if not names:
        raise HTTPException(404, "this file has no token embedding table")
    name = names[0]
    shape = wf.tensor(name).shape
    vocab_size = shape[1] if len(shape) > 1 else 0  # rows: one per token
    dim = shape[0] if shape else 0  # columns: the vector width
    if token_id >= vocab_size:
        raise HTTPException(
            400, f"token id {token_id} is outside this vocabulary ({vocab_size} rows)"
        )
    vec = wf.vector(name, token_id, limit=limit)
    text = None
    try:
        from .gguf import read_tokenizer

        tok = read_tokenizer(wf.path)
        text = tok.decode([token_id])
    except Exception:
        pass
    return {
        "model": model,
        "tensor": name,
        "token_id": token_id,
        "token": text,
        "vocab_size": vocab_size,
        "dim": dim,
        "shown": len(vec),
        "values": [round(v, 6) for v in vec],
    }


# ---------------------------------------------------------------------------
# static
# ---------------------------------------------------------------------------
@app.get("/gateway")
def gateway_page() -> HTMLResponse:
    html = (WEB_DIR / "gateway.html").read_text(encoding="utf-8")
    return HTMLResponse(html.replace("__NAYAN_TOKEN__", SESSION_TOKEN))


@app.get("/api/gateway")
def gateway_state() -> dict:
    return {
        "enabled": bool(getattr(app.state, "gateway_key", "")),
        "key": getattr(app.state, "gateway_key", ""),
        "models": [m.public() for m in REGISTRY.models],
        "policy": POLICY.to_dict(),
        "capture_bodies": STORE.capture_bodies,
        "retention_days": STORE.retention_days,
    }


class ModelIn(BaseModel):
    alias: str
    model: str
    base_url: str
    provider: str = "openai"
    api_key_env: str = ""
    context: int = 0
    notes: str = ""


@app.post("/api/registry/models")
def add_model(req: ModelIn) -> dict:
    if req.api_key_env and not re.match(r"^[A-Z][A-Z0-9_]{0,63}$", req.api_key_env):
        raise HTTPException(400, "api_key_env must look like OPENAI_API_KEY")
    from .registry import ModelEntry

    try:
        # the registry validates the URL in __post_init__: scheme, credentials,
        # metadata addresses and link-local space
        entry = ModelEntry(**req.model_dump())
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    REGISTRY.add(entry)
    REGISTRY.save()
    return {"models": [m.public() for m in REGISTRY.models]}


@app.delete("/api/registry/models/{alias}")
def remove_model(alias: str) -> dict:
    if not REGISTRY.remove(alias):
        raise HTTPException(404, "no such model")
    REGISTRY.save()
    return {"models": [m.public() for m in REGISTRY.models]}


@app.get("/api/registry/probe/{alias}")
def probe_model(alias: str) -> dict:
    return REGISTRY.probe(alias)


class RouteIn(BaseModel):
    task: str = ""
    model: str = ""
    priority: int = 100
    default: str = ""
    fallback: str = ""


@app.post("/api/routing")
def set_routing(req: RouteIn) -> dict:
    if req.task and req.model:
        POLICY.add_rule(Rule(task=req.task, model=req.model, priority=req.priority))
    if req.default:
        POLICY.default = req.default
    if req.fallback is not None and req.fallback != "":
        POLICY.fallback = req.fallback
    _save_policy()
    return POLICY.to_dict()


@app.delete("/api/routing/{task}")
def delete_rule(task: str) -> dict:
    POLICY.remove_rule(task)
    _save_policy()
    return POLICY.to_dict()


@app.get("/api/runs")
def list_runs(limit: int = 50) -> dict:
    return {"runs": STORE.list(limit)}


@app.get("/api/runs/{run_id}/timeline")
def run_timeline(run_id: str) -> dict:
    items = STORE.timeline(run_id)
    if not items:
        raise HTTPException(404, "no such run")
    return {"run_id": run_id, "items": items}


class EventIn(BaseModel):
    type: str
    call_id: str | None = None
    parent_id: str | None = None
    tool: str | None = None
    duration_ms: float | None = None
    data: dict = {}
    error: str | None = None


@app.post("/api/runs/{run_id}/events")
def add_event(run_id: str, req: EventIn) -> dict:
    """Let an integration report what nayan cannot see -- a tool actually running.

    These are stored with source="reported" so the timeline never pretends
    nayan observed them.
    """
    run = STORE.get(run_id)
    if run is None:
        raise HTTPException(404, "no such run")
    if req.type in ("run_completed", "run_failed"):
        already = [e.type for e in run.events if e.type in ("run_completed", "run_failed")]
        if already:
            raise HTTPException(
                409,
                f"this run is already finished ({already[0]}); a run has one "
                "terminal event and it is not overwritten",
            )
    try:
        ev = Event(
            id=new_event_id(),
            run_id=run_id,
            at=time.time(),
            type=req.type,
            source="reported",
            call_id=req.call_id,
            parent_id=req.parent_id,
            tool=req.tool,
            duration_ms=req.duration_ms,
            data=req.data,
            error=req.error,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    STORE.record_event(ev)
    return ev.to_dict()


class InvestigateIn(BaseModel):
    model: str
    max_new_tokens: int = 32


@app.post("/api/runs/{run_id}/calls/{call_id}/investigate")
def investigate(run_id: str, call_id: str, req: InvestigateIn) -> dict:
    try:
        return investigate_call(
            STORE, run_id, call_id, req.model, req.max_new_tokens, save_trace=_save_trace
        )
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.post("/api/runs/{run_id}/calls/{call_id}/replay")
def replay(run_id: str, call_id: str) -> dict:
    try:
        return replay_call(STORE, run_id, call_id, REGISTRY)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc


class CaseIn(BaseModel):
    run_id: str
    call_id: str
    name: str = ""
    comparison: str = "exact"  # exact | contains | ignore


class PatchIn(BaseModel):
    model: str
    clean: str
    corrupted: str
    layer: int
    target: str
    position: int | None = None
    run_id: str | None = None
    call_id: str | None = None


@app.post("/api/experiments/patch")
def patch_experiment(req: PatchIn) -> dict:
    """Activation patching: does this layer and position carry the answer?

    Runs the model three times and reports the target token's probability
    before, after, and with the clean vector patched into the corrupted run.
    """
    try:
        res = activation_patch(
            req.model,
            req.clean,
            req.corrupted,
            req.layer,
            req.target,
            req.position,
            req.run_id,
            req.call_id,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(503, f"{type(exc).__name__}: {exc}") from exc
    EXPERIMENTS.add(res)
    return res.to_dict()


@app.get("/api/experiments")
def list_experiments() -> dict:
    return {"experiments": EXPERIMENTS.list()}


@app.get("/api/experiments/{exp_id}")
def get_experiment(exp_id: str) -> dict:
    exp = EXPERIMENTS.get(exp_id)
    if exp is None:
        raise HTTPException(404, "no such experiment")
    return exp


@app.delete("/api/experiments/{exp_id}")
def delete_experiment(exp_id: str) -> dict:
    if not EXPERIMENTS.delete(exp_id):
        raise HTTPException(404, "no such experiment")
    return {"deleted": exp_id}


@app.get("/api/regressions")
def list_cases() -> dict:
    return {"cases": CASES.list()}


@app.post("/api/regressions")
def save_case(req: CaseIn) -> dict:
    run = STORE.get(req.run_id)
    if run is None:
        raise HTTPException(404, "no such run")
    call = next((c for c in run.calls if c.id == req.call_id), None)
    if call is None:
        raise HTTPException(404, "no such call")
    if (call.request or {}).get("captured") is False:
        raise HTTPException(400, "this call stored no body, so it cannot become a case")
    alias = call.decision.get("model") or ""
    entry = REGISTRY.get(alias) if alias else None
    case = CASES.add(
        name=req.name or f"{run.id}/{call.id}",
        request=call.request,
        expected=call.response or {},
        model_alias=alias,
        upstream_model=(entry.model if entry else (call.request or {}).get("model_alias", "")),
        source={"run_id": run.id, "call_id": call.id},
        comparison={"text": req.comparison or "exact", "tool_calls": "exact"},
    )
    return case


@app.delete("/api/regressions/{case_id}")
def delete_case(case_id: str) -> dict:
    if not CASES.delete(case_id):
        raise HTTPException(404, "no such case")
    return {"deleted": case_id}


@app.post("/api/regressions/{case_id}/run")
def run_case(case_id: str) -> dict:
    case = CASES.get(case_id)
    if case is None:
        raise HTTPException(404, "no such case")
    try:
        return run_regression_case(case, REGISTRY)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict:
    run = STORE.get(run_id)
    if run is None:
        raise HTTPException(404, "no such run")
    return RunStore._as_dict(run)


@app.delete("/api/runs/{run_id}")
def delete_run(run_id: str) -> dict:
    if not STORE.delete(run_id):
        raise HTTPException(404, "no such run")
    return {"deleted": run_id}


@app.get("/")
def index() -> HTMLResponse:
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(html.replace("__NAYAN_TOKEN__", SESSION_TOKEN))


@app.get("/{path:path}")
def static(path: str) -> FileResponse:
    target = (WEB_DIR / path).resolve()
    if WEB_DIR.resolve() not in target.parents and target != WEB_DIR.resolve():
        raise HTTPException(404, "not found")
    if not target.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(target)


def main(
    host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True, gateway: bool = False
) -> None:
    import uvicorn

    url = f"http://{host}:{port}"
    print(f"nayan {__version__}  ->  {url}")
    if gateway:
        key = enable_gateway()
        print()
        print("  gateway open for agents", flush=True)
        print(f"    base_url : {url}/v1", flush=True)
        print(f"    api_key  : {key}", flush=True)
        print("    routing  : send X-Nayan-Task to match a rule, X-Nayan-Run to group calls")
        print(f"    console  : {url}/gateway")
        if host not in ("127.0.0.1", "localhost"):
            print("    warning  : bound beyond localhost -- anyone who can reach this")
            print("               port and knows the key can spend your model credits")
        print()
    if open_browser:
        try:
            import threading
            import webbrowser

            threading.Timer(1.2, lambda: webbrowser.open(url)).start()
        except Exception:
            pass
    uvicorn.run(app, host=host, port=port, log_level="warning")
