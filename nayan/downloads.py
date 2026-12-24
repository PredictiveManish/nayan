"""nayan.downloads -- fetch a model, with progress you can watch.

Two sources, one job list. Downloads run in a background thread and report
bytes as they land, so the dashboard can show real progress instead of a
spinner. Nothing here runs without an explicit request from the user.
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Job:
    id: str
    kind: str  # "hf" | "ollama"
    target: str
    status: str = "queued"  # queued | running | done | error | cancelled
    message: str = ""
    bytes_done: int = 0
    bytes_total: int = 0
    files_done: int = 0
    files_total: int = 0
    path: str = ""
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    log: list[str] = field(default_factory=list)
    _cancel: bool = False

    @property
    def pct(self) -> float:
        if self.bytes_total:
            return round(100.0 * self.bytes_done / self.bytes_total, 1)
        if self.files_total:
            return round(100.0 * self.files_done / self.files_total, 1)
        return 0.0

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "target": self.target,
            "status": self.status,
            "message": self.message,
            "bytes_done": self.bytes_done,
            "bytes_total": self.bytes_total,
            "pct": self.pct,
            "files_done": self.files_done,
            "files_total": self.files_total,
            "path": self.path,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "log": self.log[-40:],
            "elapsed_s": round((self.finished_at or time.time()) - self.started_at, 1),
        }


_JOBS: dict[str, Job] = {}
_LOCK = threading.Lock()


def _register(job: Job) -> Job:
    with _LOCK:
        _JOBS[job.id] = job
    return job


def get(job_id: str) -> Job | None:
    with _LOCK:
        return _JOBS.get(job_id)


def list_jobs() -> list[dict]:
    with _LOCK:
        return [j.to_dict() for j in sorted(_JOBS.values(), key=lambda j: -j.started_at)]


def cancel(job_id: str) -> bool:
    with _LOCK:
        job = _JOBS.get(job_id)
        if job is None or job.status not in ("queued", "running"):
            return False
        job._cancel = True
        job.message = "cancelling..."
        return True


# ---------------------------------------------------------------------------
# Hugging Face
# ---------------------------------------------------------------------------
def download_hf(
    repo_id: str,
    quant: str = "q4_k_m",
    prefer_gguf: bool = False,
    revision: str = "main",
) -> Job:
    """Download a repo from the Hub. Returns a job you can poll.

    With ``prefer_gguf`` it fetches only the single ``.gguf`` file matching the
    quant, which is what most people actually want: a 4-bit file they can run,
    not 16 GB of safetensors.
    """
    job = _register(Job(id=uuid.uuid4().hex[:8], kind="hf", target=repo_id))
    threading.Thread(
        target=_run_hf, args=(job, repo_id, quant, prefer_gguf, revision), daemon=True
    ).start()
    return job


def _run_hf(job: Job, repo_id: str, quant: str, prefer_gguf: bool, revision: str) -> None:
    try:
        from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    except Exception as exc:
        job.status, job.message = (
            "error",
            f"huggingface_hub is not installed ({exc}). Run: pip install huggingface_hub",
        )
        job.finished_at = time.time()
        return

    job.status = "running"
    job.message = "listing files"
    try:
        info = HfApi().model_info(repo_id, revision=revision, files_metadata=True)
    except Exception as exc:
        job.status, job.message = "error", f"could not read {repo_id}: {exc}"
        job.finished_at = time.time()
        return

    siblings = list(info.siblings or [])
    ggufs = [s for s in siblings if s.rfilename.endswith(".gguf")]
    job.bytes_total = sum(int(s.size or 0) for s in siblings)
    job.log.append(f"{repo_id}: {len(siblings)} files, {job.bytes_total / 1e9:.2f} GB total")

    try:
        if prefer_gguf and ggufs:
            want = quant.lower().replace("-", "_")
            pick = None
            for s in ggufs:
                name = s.rfilename.lower()
                if want in name and "mmproj" not in name:
                    pick = s
                    break
            pick = pick or max(ggufs, key=lambda s: int(s.size or 0))
            job.files_total = job.files_done = 1
            job.bytes_total = int(pick.size or 0)
            job.message = f"downloading {pick.rfilename}"
            job.log.append(f"picked {pick.rfilename} ({job.bytes_total / 1e9:.2f} GB)")
            download_fn: Any = hf_hub_download
            byte_tqdm = _make_tqdm(job, mode="bytes")
            kw: dict[str, Any] = {
                "repo_id": repo_id,
                "filename": pick.rfilename,
                "revision": revision,
            }
            if byte_tqdm is not None:
                kw["tqdm_class"] = byte_tqdm
            path = download_fn(**kw)
            job.path = str(path)
            job.bytes_done = job.bytes_total
            job.log.append(f"saved to {path}")
        else:
            allow = [
                "*.json",
                "*.safetensors",
                "*.model",
                "tokenizer*",
                "*.txt",
                "*.jinja",
                "*.py",
                "*.md",
            ]
            if ggufs:
                allow.append("*.gguf")
            job.files_total = (
                len([s for s in siblings if any(_match(s.rfilename, a) for a in allow)]) or 1
            )
            job.message = "downloading weights"

            def _progress(n: int, total: int, _j=job) -> None:
                _j.files_done = n
                _j.files_total = total or _j.files_total
                _j.bytes_done = int(_j.bytes_total * (n / max(total, 1)))
                if _j._cancel:
                    raise RuntimeError("cancelled by user")

            file_tqdm = _make_tqdm(job, mode="files", on_update=_progress)
            snap_kw: dict[str, Any] = {
                "repo_id": repo_id,
                "revision": revision,
                "allow_patterns": allow,
                "ignore_patterns": ["*.pth", "*.bin", "*.msgpack", "*.h5"],
            }
            if file_tqdm is not None:
                snap_kw["tqdm_class"] = file_tqdm
            path = snapshot_download(**snap_kw)
            job.path = str(path)
            job.bytes_done = job.bytes_total
            job.log.append(f"saved to {path}")

        job.status = "done"
        job.message = "finished"
        job.finished_at = time.time()
    except Exception as exc:
        job.status = "error"
        job.message = str(exc)[:500]
        job.finished_at = time.time()


def _make_tqdm(job: Job, mode: str = "bytes", on_update=None):
    """Build a silent tqdm subclass that feeds Hub progress into a Job."""
    try:
        from tqdm.auto import tqdm as _tqdm
    except Exception:
        return None

    class _JobTqdm(_tqdm):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("disable", False)
            kwargs["file"] = open(os.devnull, "w", encoding="utf-8")
            self._devnull = kwargs["file"]
            super().__init__(*args, **kwargs)

        def update(self, n=1):
            res = super().update(n)
            if job._cancel:
                raise RuntimeError("cancelled by user")
            if on_update is not None:
                on_update(int(self.n), int(self.total or 0))
            elif mode == "bytes":
                job.bytes_done = int(self.n)
                if self.total:
                    job.bytes_total = int(self.total)
            return res

        def close(self):
            try:
                super().close()
            finally:
                if getattr(self, "_devnull", None) is not None:
                    try:
                        self._devnull.close()
                    except OSError:
                        pass
                    self._devnull = None

    return _JobTqdm


def _match(name: str, pattern: str) -> bool:
    import fnmatch

    return fnmatch.fnmatch(name, pattern)


# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------
def download_ollama(name: str, host: str | None = None) -> Job:
    job = _register(Job(id=uuid.uuid4().hex[:8], kind="ollama", target=name))
    threading.Thread(target=_run_ollama, args=(job, name, host), daemon=True).start()
    return job


def _run_ollama(job: Job, name: str, host: str | None) -> None:
    import json
    import os
    import httpx

    base = (host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
    if not base.startswith("http"):
        base = "http://" + base
    job.status = "running"
    job.message = "contacting Ollama"
    try:
        with httpx.Client(base_url=base, timeout=None) as c:
            with c.stream("POST", "/api/pull", json={"model": name, "stream": True}) as r:
                if r.status_code >= 400:
                    raise RuntimeError(f"Ollama /api/pull -> {r.status_code}: {r.read()[:200]!r}")
                for line in r.iter_lines():
                    if not line:
                        continue
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        continue
                    if ev.get("status"):
                        job.message = ev["status"]
                        job.log.append(ev["status"])
                    if ev.get("total"):
                        job.bytes_total = int(ev["total"])
                        job.bytes_done = int(ev.get("completed") or 0)
                    if ev.get("error"):
                        raise RuntimeError(ev["error"])
                    if job._cancel:
                        raise RuntimeError("cancelled by user")
        job.status = "done"
        job.message = "pulled"
        job.finished_at = time.time()
    except Exception as exc:
        job.status = "error"
        job.message = str(exc)[:500]
        job.finished_at = time.time()


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------
def search_hf(query: str, limit: int = 15, gguf_only: bool = False) -> list[dict]:
    """Find models on the Hub, with the sizes you need to decide."""
    try:
        from huggingface_hub import HfApi
    except Exception as exc:
        raise RuntimeError(f"huggingface_hub is not installed: {exc}") from exc
    api = HfApi()
    out = []
    for m in api.list_models(search=query, limit=limit * 3, sort="downloads"):
        if gguf_only and "gguf" not in {t.lower() for t in (m.tags or [])}:
            continue
        out.append(
            {
                "id": m.id,
                "downloads": m.downloads,
                "likes": m.likes,
                "updated": str(m.last_modified or "")[:10],
                "tags": [t for t in (m.tags or []) if not t.startswith("license:")][:8],
                "gguf": "gguf" in {t.lower() for t in (m.tags or [])},
                "pipeline": m.pipeline_tag,
            }
        )
        if len(out) >= limit:
            break
    return out
