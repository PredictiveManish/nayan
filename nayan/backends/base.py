"""nayan.backends -- one interface, three levels of visibility.

======================  ==============  ================  ==================
                        transformers    ollama            openai-compatible
======================  ==============  ================  ==================
token ids               exact           exact (GGUF)      reported / top-k
logits                  all 50k+        top-k only        top-k only
attention per head      yes             no                no
residual stream         yes             no                no
logit lens              yes             no                no
KV cache bytes          measured        computed          unknown
prefill/decode timing   measured        measured          measured
======================  ==============  ================  ==================
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from ..trace import Capabilities, TokenRecord, Trace

EventFn = Callable[[str, dict], None]


@dataclass
class RunParams:
    """Everything that changes the numbers you will look at."""

    #: 0 means "keep going until the model emits an end token or the context
    #: window is full". A positive number is a user-set ceiling, not a default.
    max_new_tokens: int = 0
    temperature: float = 0.0  # 0 = greedy, deterministic
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    seed: int | None = None
    system: str = ""
    raw_prompt: bool = False  # skip the chat template
    capture_attention: bool = True
    capture_layers: bool = True
    max_candidates: int = 10
    stop_at_eos: bool = True
    ctx: int | None = None

    def to_dict(self) -> dict:
        return {
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "seed": self.seed,
            "system": self.system,
            "raw_prompt": self.raw_prompt,
            "capture_attention": self.capture_attention,
            "capture_layers": self.capture_layers,
        }

    @classmethod
    def from_dict(cls, d: dict | None) -> "RunParams":
        d = d or {}
        allowed = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in allowed and v is not None})


class BackendError(RuntimeError):
    """A backend could not do what was asked, with a message worth showing."""


class Backend:
    name = "base"
    capabilities = Capabilities()

    def available(self) -> bool:
        return True

    def list_models(self) -> list:
        return []

    def describe(self, model_id: str) -> dict:
        raise NotImplementedError

    def tokenize(self, model_id: str, text: str) -> list[TokenRecord]:
        raise BackendError(f"{self.name} cannot tokenise offline")

    def run(
        self,
        model_id: str,
        prompt: str,
        params: RunParams | None = None,
        on_event: EventFn | None = None,
    ) -> Trace:
        raise NotImplementedError

    # -- helpers ------------------------------------------------------------
    @staticmethod
    def _emit(on_event: EventFn | None, kind: str, **payload: Any) -> None:
        if on_event:
            try:
                on_event(kind, payload)
            except Exception:
                pass


def capabilities_table() -> list[dict]:
    """The honest feature matrix, used by the UI and the README."""
    return [
        {"feature": "Exact token ids", "transformers": True, "ollama": True, "cloud": "top-k only"},
        {"feature": "Full logit vector", "transformers": True, "ollama": False, "cloud": False},
        {
            "feature": "Top-k probabilities",
            "transformers": True,
            "ollama": "if server supports",
            "cloud": True,
        },
        {"feature": "Attention per head", "transformers": True, "ollama": False, "cloud": False},
        {
            "feature": "Residual stream per layer",
            "transformers": True,
            "ollama": False,
            "cloud": False,
        },
        {"feature": "Logit lens per layer", "transformers": True, "ollama": False, "cloud": False},
        {"feature": "KV cache tensors", "transformers": True, "ollama": "computed", "cloud": False},
        {"feature": "Prefill / decode split", "transformers": True, "ollama": True, "cloud": True},
        {"feature": "Weight bytes", "transformers": True, "ollama": True, "cloud": False},
    ]
