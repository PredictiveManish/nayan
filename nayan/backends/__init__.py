"""nayan.backends -- pick the right lens for a model.

Model ids are namespaced so the same string always means the same thing:

    ollama:llama3.2:3b              a model in the local Ollama store
    hf:HuggingFaceTB/SmolLM2-135M   a Hugging Face repo (cached or downloadable)
    gguf:/abs/path/model.gguf       a loose file on disk
    cloud:openai:gpt-4o-mini        a hosted, OpenAI-compatible endpoint
"""

from __future__ import annotations

from .base import Backend, BackendError, RunParams, capabilities_table

__all__ = [
    "Backend",
    "BackendError",
    "RunParams",
    "capabilities_table",
    "open_backend",
    "backend_for",
    "list_backends",
    "BackendRegistry",
]


class BackendRegistry:
    """Lazily constructs backends so an uninstalled dependency costs nothing."""

    def __init__(self) -> None:
        self._instances: dict[str, Backend] = {}

    def get(self, kind: str) -> Backend:
        kind = kind or "transformers"
        if kind in self._instances:
            return self._instances[kind]
        if kind == "transformers":
            from .transformers_backend import TransformersBackend

            be: Backend = TransformersBackend()
        elif kind == "ollama":
            from .ollama_backend import OllamaBackend

            be = OllamaBackend()
        elif kind == "gguf":
            from .gguf_backend import GGUFBackend

            be = GGUFBackend()
        elif kind.startswith("cloud"):
            from .cloud_backend import CloudBackend

            provider = kind.split(":", 1)[1] if ":" in kind else "openai"
            be = CloudBackend(provider=provider)
        else:
            raise BackendError(f"unknown backend {kind!r}")
        self._instances[kind] = be
        return be

    def reset(self) -> None:
        self._instances.clear()


_REGISTRY = BackendRegistry()


def open_backend(kind: str) -> Backend:
    return _REGISTRY.get(kind)


def backend_for(model_id: str) -> str:
    """Which backend can open this model id?"""
    if model_id.startswith("ollama:"):
        return "ollama"
    if model_id.startswith("hf:"):
        return "transformers"
    if model_id.startswith("cloud:"):
        parts = model_id.split(":", 2)
        return f"cloud:{parts[1]}" if len(parts) > 2 else "cloud:openai"
    if model_id.startswith("gguf:"):
        return "gguf"  # readable offline: tokenizer + memory, no generation
    return "transformers"


def list_backends(probe: bool = True) -> list[dict]:
    """Every backend, whether it is usable right now, and why not."""
    from .. import config as cfg

    out = []
    for kind, label in (
        ("transformers", "Deep (local weights)"),
        ("ollama", "Ollama (local server)"),
        ("gguf", "GGUF file (offline)"),
    ):
        be = open_backend(kind)
        ok = be.available() if probe else None
        out.append(
            {
                "kind": kind,
                "label": label,
                "available": ok,
                "reason": None if ok else getattr(be, "unavailable_reason", ""),
                "capabilities": be.capabilities.to_dict(),
            }
        )
    for p in cfg.masked_providers():
        kind = f"cloud:{p['name']}"
        try:
            be = open_backend(kind)
            # Only spend a network round trip on a provider that could answer:
            # a key is present, or it is a local server.
            worth_probing = bool(p["configured"] or p["local"])
            ok = be.available() if (probe and worth_probing) else None
            reason = None if ok else getattr(be, "unavailable_reason", "")
        except BackendError as exc:
            ok, reason = False, str(exc)
        out.append(
            {
                "kind": kind,
                "label": p["label"] if p["local"] else f"{p['label']} (cloud)",
                "available": ok,
                "reason": reason,
                "capabilities": be.capabilities.to_dict(),
                "configured": p["configured"],
                "base_url": p["base_url"],
            }
        )
    return out
