"""nayan.backends.gguf -- a model file, opened without running it.

A ``.gguf`` on disk carries its own vocabulary, its own architecture and its own
tensor table. That is enough to answer two of the most common questions exactly
-- "how does this model tokenise my text" and "how much memory will it need" --
with no server, no GPU and no weights in RAM.
"""

from __future__ import annotations

from pathlib import Path

from ..gguf import GGUFTokenizer, GGUFError, read_gguf
from ..memory import estimate_gguf
from ..trace import Capabilities, TokenRecord, Trace
from .base import Backend, BackendError, EventFn, RunParams

CAPS = Capabilities(
    attention=False,
    hidden_states=False,
    logit_lens=False,
    kv_tensors=False,
    kv_estimate=True,
    logprobs="none",
    logprobs_k=0,
    tokenizer="exact",
    timings=False,
    memory_rss=False,
    weights=True,
    remote=False,
)


class GGUFBackend(Backend):
    name = "gguf"
    capabilities = CAPS

    def __init__(self) -> None:
        self._tok: dict[str, GGUFTokenizer] = {}
        self._card: dict[str, object] = {}

    def available(self) -> bool:
        return True

    @property
    def unavailable_reason(self) -> str:
        return ""

    @staticmethod
    def _path(model_id: str) -> str:
        if model_id.startswith("gguf:"):
            return model_id[len("gguf:") :]
        return model_id

    def _load(self, model_id: str):
        import os

        path = os.path.expandvars(os.path.expanduser(self._path(model_id)))
        if not Path(path).is_file():
            raise BackendError(f"no such file: {path}")
        if path not in self._card:
            try:
                card, tok = read_gguf(path, with_tokenizer=True)
            except GGUFError as exc:
                raise BackendError(str(exc)) from exc
            self._card[path] = card
            if tok is not None:
                self._tok[path] = tok
        return self._card[path], self._tok.get(path)

    def list_models(self) -> list:
        from ..discovery import scan_gguf_files

        return scan_gguf_files()

    def describe(self, model_id: str) -> dict:
        card, tok = self._load(model_id)
        out = card.to_dict()
        out["tokenizer_family"] = tok.family if tok else "unknown"
        out["capabilities"] = CAPS.to_dict()
        out["can_generate"] = False
        out["note"] = (
            "This file can be tokenised and measured offline. To generate text and "
            "watch the decision, serve it with Ollama or llama.cpp."
        )
        return out

    def tokenize(self, model_id: str, text: str) -> list[TokenRecord]:
        _, tok = self._load(model_id)
        if tok is None:
            raise BackendError(f"{model_id} carries no tokenizer vocabulary")
        out = []
        for i, rec in enumerate(tok.explain(text)):
            out.append(
                TokenRecord(
                    index=i,
                    id=rec["id"],
                    text=rec["text"],
                    piece=rec["piece"],
                    bytes=rec["bytes"],
                    n_bytes=rec["n_bytes"],
                    special=rec["special"],
                    type=rec["type"],
                    offset=rec["offset"],
                )
            )
        return out

    def memory(self, model_id: str, seq_len: int, kv_dtype: str = "fp16") -> dict:
        card, _ = self._load(model_id)
        return estimate_gguf(card, seq_len, kv_dtype=kv_dtype).to_dict()

    def run(
        self,
        model_id: str,
        prompt: str,
        params: RunParams | None = None,
        on_event: EventFn | None = None,
    ) -> Trace:
        raise BackendError(
            "nayan cannot generate from a bare .gguf file: that needs a runtime. "
            "Either start Ollama (`ollama serve`, then `ollama create name -f Modelfile`), "
            "or point the cloud backend at a llama.cpp server "
            "(`nayan providers add llamacpp http://localhost:8080/v1`)."
        )
