"""nayan.discovery -- find every model already on this machine.

People rarely know what they have. A laptop with Ollama, LM Studio, a couple of
Hugging Face downloads and a stray ``.gguf`` in a project folder can hold a
dozen models in four different layouts. This module walks all of them and
returns one flat list of :class:`ModelRef`, each tagged with which backends can
actually open it.
"""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from . import gguf as gguf_mod
from .memory import human

# Directories people actually keep models in.
DEFAULT_SCAN_DIRS = [
    "~/models",
    "~/.lmstudio/models",
    "~/.cache/lm-studio/models",
    "~/.local/share/lm-studio/models",
    "~/llama.cpp/models",
    "~/gguf",
    "~/Downloads",
]

OLLAMA_DEFAULT = "http://localhost:11434"
COMMON_SERVERS = [
    ("ollama", "http://localhost:11434"),
    ("lmstudio", "http://localhost:1234"),
    ("vllm", "http://localhost:8000"),
    ("llamacpp", "http://localhost:8080"),
]


@dataclass
class ModelRef:
    """One model, wherever it lives, with whatever we could learn cheaply."""

    id: str
    name: str
    source: str  # ollama | hf | gguf | lmstudio | cloud
    path: str = ""
    fmt: str = "gguf"  # gguf | safetensors | remote
    size_bytes: int = 0
    architecture: str = ""
    params: int = 0
    quant: str = ""
    context_length: int = 0
    n_layers: int = 0
    hidden_size: int = 0
    n_heads: int = 0
    n_kv_heads: int = 0
    head_dim: int = 0
    vocab_size: int = 0
    backends: list[str] = field(default_factory=list)
    deep: bool = False  # can we open every layer?
    tokenizer_available: bool = False
    running: bool = False
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {
            "id": self.id,
            "name": self.name,
            "source": self.source,
            "path": self.path,
            "format": self.fmt,
            "size_bytes": self.size_bytes,
            "size_human": human(self.size_bytes),
            "architecture": self.architecture,
            "params": self.params,
            "params_human": _params_human(self.params),
            "quant": self.quant,
            "context_length": self.context_length,
            "n_layers": self.n_layers,
            "hidden_size": self.hidden_size,
            "n_heads": self.n_heads,
            "n_kv_heads": self.n_kv_heads,
            "head_dim": self.head_dim,
            "vocab_size": self.vocab_size,
            "backends": self.backends,
            "deep": self.deep,
            "tokenizer_available": self.tokenizer_available,
            "running": self.running,
        }
        d.update(self.extra)
        return d


def _params_human(n: int) -> str:
    if not n:
        return "?"
    if n >= 1e9:
        return f"{n / 1e9:.1f}B"
    if n >= 1e6:
        return f"{n / 1e6:.0f}M"
    return f"{n / 1e3:.0f}K"


# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------
def ollama_root() -> Path:
    env = os.environ.get("OLLAMA_MODELS")
    return Path(env).expanduser() if env else Path.home() / ".ollama" / "models"


def scan_ollama_store(root: Path | None = None) -> list[ModelRef]:
    """Read Ollama's manifest store directly -- no server needed."""
    root = root or ollama_root()
    manifests = root / "manifests"
    if not manifests.is_dir():
        return []
    out: list[ModelRef] = []
    for path in manifests.rglob("*"):
        if not path.is_file():
            continue
        try:
            man = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        layers = man.get("layers") or []
        model_layer = next(
            (l for l in layers if "image.model" in str(l.get("mediaType", ""))), None
        )
        if model_layer is None:
            # fall back to the largest layer
            model_layer = max(layers, key=lambda l: l.get("size", 0), default=None)
        if model_layer is None:
            continue
        digest = str(model_layer.get("digest", "")).replace(":", "-")
        blob = root / "blobs" / digest
        rel = path.relative_to(manifests)
        parts = rel.parts
        name = f"{parts[-2]}:{parts[-1]}" if len(parts) >= 2 else path.name
        ref = ModelRef(
            id=f"ollama:{name}",
            name=name,
            source="ollama",
            path=str(blob),
            fmt="gguf",
            size_bytes=int(model_layer.get("size", 0)),
            backends=["ollama", "gguf"],
        )
        if blob.is_file() and gguf_mod.is_gguf(blob):
            try:
                card, _ = gguf_mod.read_gguf(blob, with_tokenizer=False)
                _fill_from_card(ref, card)
                ref.backends = ["ollama", "gguf"]
            except Exception:
                pass
        else:
            ref.extra["note"] = "blob missing; run `ollama pull` again"
        ref.tokenizer_available = True
        out.append(ref)
    out.sort(key=lambda m: m.name)
    return out


def _fill_from_card(ref: ModelRef, card) -> None:
    ref.architecture = card.architecture
    ref.params = card.params
    ref.context_length = card.context_length
    ref.n_layers = card.n_layers
    ref.hidden_size = card.hidden_size
    ref.n_heads = card.n_heads
    ref.n_kv_heads = card.n_kv_heads
    ref.head_dim = card.head_dim
    ref.vocab_size = card.vocab_size
    ref.size_bytes = card.tensor_bytes or ref.size_bytes
    ref.quant = " / ".join(card.quant_mix) if card.quant_mix else ""
    ref.extra["has_chat_template"] = card.has_chat_template
    ref.extra["tokenizer_model"] = card.tokenizer_model


def ollama_blob_for(name: str, root: Path | None = None) -> Path | None:
    """Locate the GGUF blob behind an Ollama model name like ``llama3.2:3b``."""
    root = root or ollama_root()
    tag = name if ":" in name else f"{name}:latest"
    model, tag_name = tag.split(":", 1)
    candidates = [
        root / "manifests" / "registry.ollama.ai" / "library" / model / tag_name,
        root / "manifests" / "registry.ollama.ai" / model / tag_name,
    ]
    for c in candidates:
        if c.is_file():
            try:
                man = json.loads(c.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            for layer in man.get("layers", []):
                if "image.model" in str(layer.get("mediaType", "")):
                    blob = root / "blobs" / str(layer["digest"]).replace(":", "-")
                    return blob if blob.is_file() else None
    # last resort: search every manifest
    for path in (root / "manifests").rglob(tag_name) if (root / "manifests").is_dir() else []:
        if model in path.as_posix():
            try:
                man = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            for layer in man.get("layers", []):
                if "image.model" in str(layer.get("mediaType", "")):
                    blob = root / "blobs" / str(layer["digest"]).replace(":", "-")
                    return blob if blob.is_file() else None
    return None


# ---------------------------------------------------------------------------
# Hugging Face cache
# ---------------------------------------------------------------------------
def hf_cache_root() -> Path:
    """The Hub cache, resolved the same way huggingface_hub itself resolves it."""
    try:
        from huggingface_hub import constants

        return Path(constants.HF_HUB_CACHE)
    except Exception:
        pass
    for env in ("HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE"):
        if os.environ.get(env):
            return Path(os.environ[env]).expanduser()
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser() / "hub"
    if os.environ.get("XDG_CACHE_HOME"):
        return Path(os.environ["XDG_CACHE_HOME"]).expanduser() / "huggingface" / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def safetensors_summary(path: Path) -> tuple[int, int]:
    """(parameter count, weight bytes) from a safetensors header -- no loading."""
    try:
        with open(path, "rb") as f:
            head = f.read(8)
            if len(head) < 8:
                return 0, 0
            n = struct.unpack("<Q", head)[0]
            if n <= 0 or n > 100_000_000:
                return 0, 0
            header = json.loads(f.read(n))
    except (OSError, ValueError):
        return 0, 0
    params = 0
    total = 0
    for key, info in header.items():
        if key == "__metadata__":
            continue
        shape = info.get("shape") or []
        count = 1
        for d in shape:
            count *= int(d)
        params += count
        total += count * _dtype_bytes(str(info.get("dtype", "F32")))
    return params, total


def _dtype_bytes(dtype: str) -> int:
    return {
        "F64": 8,
        "F32": 4,
        "F16": 2,
        "BF16": 2,
        "I64": 8,
        "I32": 4,
        "I16": 2,
        "I8": 1,
        "U8": 1,
        "F8_E4M3": 1,
        "F8_E5M2": 1,
    }.get(dtype, 2)


def hf_snapshot_for(repo_id: str, root: Path | None = None) -> Path | None:
    """Local snapshot directory for a Hub repo id, if it is already cached."""
    root = root or hf_cache_root()
    repo_dir = root / ("models--" + str(repo_id).replace("/", "--"))
    snaps = repo_dir / "snapshots"
    if not snaps.is_dir():
        return None
    dirs = [d for d in snaps.iterdir() if d.is_dir() and (d / "config.json").is_file()]
    if not dirs:
        return None
    return max(dirs, key=lambda d: d.stat().st_mtime)


def scan_hf_cache(root: Path | None = None) -> list[ModelRef]:
    root = root or hf_cache_root()
    if not root.is_dir():
        return []
    out: list[ModelRef] = []
    for repo in sorted(root.glob("models--*")):
        snaps = repo / "snapshots"
        if not snaps.is_dir():
            continue
        snap_dirs = [d for d in snaps.iterdir() if d.is_dir()]
        if not snap_dirs:
            continue
        snap = max(snap_dirs, key=lambda d: d.stat().st_mtime)
        config = snap / "config.json"
        shards = sorted(snap.glob("*.safetensors"))
        if not shards:
            for g in sorted(snap.glob("*.gguf")):
                if "mmproj" in g.name.lower():
                    continue
                try:
                    card, _ = gguf_mod.read_gguf(g, with_tokenizer=False)
                except Exception:
                    continue
                key = str(g.resolve())
                gref = ModelRef(
                    id=f"gguf:{key}",
                    name=g.stem,
                    source="gguf",
                    path=key,
                    fmt="gguf",
                    backends=["gguf"],
                    tokenizer_available=True,
                )
                _fill_from_card(gref, card)
                gref.deep = False
                out.append(gref)
            continue
        if not config.is_file():
            continue
        try:
            cfg = json.loads(config.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        params = 0
        weight_bytes = 0
        for shard in shards:
            p, b = safetensors_summary(shard)
            params += p
            weight_bytes += b
        name = repo.name[len("models--") :].replace("--", "/")
        ref = ModelRef(
            id=f"hf:{name}",
            name=name,
            source="hf",
            path=str(snap),
            fmt="safetensors",
            size_bytes=weight_bytes,
            params=params,
            architecture=str(cfg.get("architectures", [""])[0] or cfg.get("model_type", "")),
            n_layers=int(cfg.get("num_hidden_layers") or cfg.get("n_layer") or 0),
            hidden_size=int(cfg.get("hidden_size") or cfg.get("n_embd") or 0),
            n_heads=int(cfg.get("num_attention_heads") or cfg.get("n_head") or 0),
            n_kv_heads=int(
                cfg.get("num_key_value_heads")
                or cfg.get("num_attention_heads")
                or cfg.get("n_head")
                or 0
            ),
            context_length=int(cfg.get("max_position_embeddings") or cfg.get("n_positions") or 0),
            vocab_size=int(cfg.get("vocab_size") or 0),
            backends=["transformers"],
            deep=True,
            tokenizer_available=(snap / "tokenizer.json").is_file()
            or (snap / "tokenizer.model").is_file(),
        )
        ref.head_dim = int(
            cfg.get("head_dim") or (ref.hidden_size // ref.n_heads if ref.n_heads else 0)
        )
        dtype = str(cfg.get("torch_dtype") or cfg.get("dtype") or "")
        ref.quant = dtype.replace("torch.", "") or ""
        ref.extra["has_chat_template"] = bool(
            cfg.get("chat_template") or (snap / "chat_template.jinja").is_file()
        )
        out.append(ref)
    return out


# ---------------------------------------------------------------------------
# Loose GGUF files
# ---------------------------------------------------------------------------
def scan_gguf_files(dirs: Iterable[str] | None = None, max_depth: int = 4) -> list[ModelRef]:
    out: list[ModelRef] = []
    seen: set[str] = set()
    for raw in dirs if dirs is not None else DEFAULT_SCAN_DIRS:
        base = Path(os.path.expanduser(str(raw)))
        if not base.is_dir():
            continue
        for path in _walk_gguf(base, max_depth):
            key = str(path.resolve())
            if key in seen:
                continue
            seen.add(key)
            try:
                card, _ = gguf_mod.read_gguf(path, with_tokenizer=False)
            except Exception:
                continue
            ref = ModelRef(
                id=f"gguf:{key}",
                name=path.stem,
                source="gguf",
                path=key,
                fmt="gguf",
                backends=["gguf"],
                tokenizer_available=True,
            )
            _fill_from_card(ref, card)
            ref.deep = False
            out.append(ref)
    return out


def _walk_gguf(base: Path, max_depth: int):
    base_depth = len(base.parts)
    for root, dirs, files in os.walk(base):
        if len(Path(root).parts) - base_depth >= max_depth:
            dirs[:] = []
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in ("node_modules", "blobs")]
        for f in files:
            if f.endswith(".gguf"):
                yield Path(root) / f


# ---------------------------------------------------------------------------
# Servers
# ---------------------------------------------------------------------------
def probe_servers(timeout: float = 0.6) -> list[dict]:
    """Which inference servers are listening right now?"""
    import urllib.request

    found = []
    for kind, url in COMMON_SERVERS:
        try:
            with urllib.request.urlopen(f"{url}/v1/models", timeout=timeout) as r:
                json.loads(r.read().decode("utf-8", "replace") or "{}")
            found.append({"kind": kind, "url": url, "openai_compatible": True})
            continue
        except Exception:
            pass
        try:
            with urllib.request.urlopen(f"{url}/api/tags", timeout=timeout) as r:
                json.loads(r.read().decode("utf-8", "replace") or "{}")
            found.append({"kind": kind, "url": url, "openai_compatible": False})
        except Exception:
            continue
    return found


# ---------------------------------------------------------------------------
# One call to rule them all
# ---------------------------------------------------------------------------
def scan_all(extra_dirs: Iterable[str] | None = None, include_servers: bool = True) -> dict:
    """Discover every local model. Never raises -- a broken store is just empty."""
    errors: list[str] = []
    models: list[ModelRef] = []

    def attempt(label: str, fn, *a, **kw):
        try:
            return fn(*a, **kw)
        except Exception as exc:  # discovery must never break the app
            errors.append(f"{label}: {type(exc).__name__}: {exc}")
            return []

    models += attempt("ollama", scan_ollama_store)
    models += attempt("huggingface", scan_hf_cache)
    models += attempt("gguf", scan_gguf_files, list(extra_dirs) if extra_dirs else None)

    # de-duplicate by resolved path, preferring the richer source
    by_path: dict[str, ModelRef] = {}
    priority = {"ollama": 0, "hf": 1, "gguf": 2}
    for m in models:
        key = m.path or m.id
        cur = by_path.get(key)
        if cur is None or priority.get(m.source, 9) < priority.get(cur.source, 9):
            by_path[key] = m
    unique = sorted(by_path.values(), key=lambda m: (m.source, m.name.lower()))

    servers = attempt("servers", probe_servers) if include_servers else []
    server_urls = {s["url"] for s in servers}
    for m in unique:
        if m.source == "ollama" and OLLAMA_DEFAULT in server_urls:
            m.running = True

    return {
        "models": [m.to_dict() for m in unique],
        "servers": servers,
        "errors": errors,
        "roots": {
            "ollama": str(ollama_root()),
            "huggingface": str(hf_cache_root()),
            "scan_dirs": [
                str(Path(os.path.expanduser(d))) for d in (extra_dirs or DEFAULT_SCAN_DIRS)
            ],
        },
        "totals": {
            "count": len(unique),
            "bytes": sum(m.size_bytes for m in unique),
            "human": human(sum(m.size_bytes for m in unique)),
            "deep_capable": sum(1 for m in unique if m.deep),
        },
    }
