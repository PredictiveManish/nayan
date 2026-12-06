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
import json
import os
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import __version__, config as cfg, discovery, downloads, weights as weights_mod
from .backends import BackendError, RunParams, backend_for, capabilities_table, list_backends, open_backend
from .gguf import GGUFError, read_gguf
from .memory import from_card, human

WEB_DIR = Path(__file__).parent / "web"
TRACE_DIR = Path(os.environ.get("NAYAN_HOME", "~/.nayan")).expanduser() / "traces"
MAX_TRACES = 200

app = FastAPI(title="nayan", version=__version__,
              description="See every number inside a language model.")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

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
@app.get("/api/health")
def health() -> dict:
    return {
        "name": "nayan",
        "version": __version__,
        "time": time.time(),
        "python": os.sys.version.split()[0],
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

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _save_trace(data: dict) -> None:
    try:
        TRACE_DIR.mkdir(parents=True, exist_ok=True)
        path = TRACE_DIR / f"{data['id']}.json"
        path.write_text(json.dumps(data))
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
            d = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        out.append({
            "id": d.get("id"), "model": d.get("model_name"), "backend": d.get("backend"),
            "prompt": (d.get("prompt") or "")[:120],
            "output": (d.get("output_text") or "")[:120],
            "created_at": d.get("created_at"),
            "steps": len(d.get("steps") or []),
            "prefill_ms": (d.get("prefill") or {}).get("duration_ms"),
        })
    return {"traces": out}


@app.get("/api/traces/{trace_id}")
def trace_detail(trace_id: str) -> dict:
    path = TRACE_DIR / f"{trace_id}.json"
    if not path.is_file():
        raise HTTPException(404, "no such trace")
    return json.loads(path.read_text())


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
    cfg.add_provider(req.name, req.base_url, req.api_key_env)
    return {"providers": cfg.masked_providers()}


# ---------------------------------------------------------------------------
# weights: the numbers inside the file
# ---------------------------------------------------------------------------
def weights_path(model: str) -> str:
    """Resolve a model id to the GGUF file behind it."""
    if model.startswith("gguf:"):
        path = model[len("gguf:"):]
    elif model.startswith("ollama:"):
        blob = discovery.ollama_blob_for(model.split(":", 1)[1])
        if blob is None:
            raise HTTPException(404, "the GGUF blob for this Ollama model is not on disk")
        path = str(blob)
    else:
        raise HTTPException(400, "weights are readable only for gguf: and ollama: models")
    path = os.path.expandvars(os.path.expanduser(path))
    if not Path(path).is_file():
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
    vocab_size = shape[1] if len(shape) > 1 else 0     # rows: one per token
    dim = shape[0] if shape else 0                     # columns: the vector width
    if token_id >= vocab_size:
        raise HTTPException(400, f"token id {token_id} is outside this vocabulary ({vocab_size} rows)")
    vec = wf.vector(name, token_id, limit=limit)
    text = None
    try:
        from .gguf import read_tokenizer
        tok = read_tokenizer(wf.path)
        text = tok.decode([token_id])
    except Exception:
        pass
    return {
        "model": model, "tensor": name, "token_id": token_id, "token": text,
        "vocab_size": vocab_size, "dim": dim,
        "shown": len(vec), "values": [round(v, 6) for v in vec],
    }


# ---------------------------------------------------------------------------
# static
# ---------------------------------------------------------------------------
@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/{path:path}")
def static(path: str) -> FileResponse:
    target = (WEB_DIR / path).resolve()
    if WEB_DIR.resolve() not in target.parents and target != WEB_DIR.resolve():
        raise HTTPException(404, "not found")
    if not target.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(target)


def main(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    import uvicorn
    url = f"http://{host}:{port}"
    print(f"nayan {__version__}  ->  {url}")
    if open_browser:
        try:
            import threading
            import webbrowser
            threading.Timer(1.2, lambda: webbrowser.open(url)).start()
        except Exception:
            pass
    uvicorn.run(app, host=host, port=port, log_level="warning")
