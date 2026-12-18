"""nayan.backends.ollama -- the local server you probably already run.

Ollama will not hand over attention weights or hidden states: the model lives in
a child process behind an HTTP API. But three things it *will* give are enough
for a genuinely useful view:

* the exact token count and prefill/decode split, measured by the server
* top-k logprobs per generated token (server permitting)
* and, because the GGUF blob is sitting on disk, nayan can read the real
  vocabulary and architecture itself -- so token ids and KV-cache size are
  exact rather than estimated.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterator

from ..discovery import ollama_blob_for, ollama_root, scan_ollama_store
from ..gguf import GGUFTokenizer, read_gguf
from ..memory import estimate_gguf, human, rss_bytes
from ..trace import (
    Candidate,
    Capabilities,
    DecodeStep,
    SamplingTrace,
    TokenRecord,
    Trace,
)
from .base import Backend, BackendError, EventFn, RunParams

CAPS = Capabilities(
    attention=False,
    hidden_states=False,
    logit_lens=False,
    kv_tensors=False,
    kv_estimate=True,
    logprobs="top_k",
    logprobs_k=5,
    tokenizer="exact",
    timings=True,
    memory_rss=False,
    weights=True,
    remote=False,
)


class OllamaBackend(Backend):
    name = "ollama"
    capabilities = CAPS

    def __init__(self, host: str | None = None, timeout: float = 300.0) -> None:
        import os

        self.host = (host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        if self.host.startswith("0.0.0.0"):
            self.host = self.host.replace("0.0.0.0", "127.0.0.1")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.timeout = timeout
        self._tok_cache: dict[str, GGUFTokenizer] = {}

    # -- http ---------------------------------------------------------------
    def _client(self):
        import httpx

        return httpx.Client(base_url=self.host, timeout=self.timeout)

    def available(self) -> bool:
        try:
            with self._client() as c:
                return c.get("/api/version", timeout=1.5).status_code == 200
        except Exception:
            return False

    @property
    def unavailable_reason(self) -> str:
        return (
            f"No Ollama server answered at {self.host}. Start it with `ollama serve`, "
            "or point NAYAN_OLLAMA_HOST at the right address."
        )

    def _get(self, path: str, **kw) -> dict:
        try:
            with self._client() as c:
                r = c.get(path, **kw)
                r.raise_for_status()
                return r.json()
        except Exception as exc:
            raise BackendError(f"Ollama GET {path} failed: {exc}") from exc

    def _post(self, path: str, payload: dict, stream: bool = False):
        try:
            import httpx

            c = self._client()
            if stream:
                return c, c.stream("POST", path, json=payload)
            r = c.post(path, json=payload)
            c.close()
            if r.status_code >= 400:
                raise BackendError(f"Ollama {path} -> {r.status_code}: {r.text[:400]}")
            return r.json()
        except BackendError:
            raise
        except Exception as exc:
            raise BackendError(f"Ollama POST {path} failed: {exc}") from exc

    # -- models -------------------------------------------------------------
    def list_models(self) -> list:
        return scan_ollama_store()

    def running_models(self) -> list[dict]:
        try:
            return self._get("/api/ps").get("models", [])
        except BackendError:
            return []

    def describe(self, model_id: str) -> dict:
        name = _strip_prefix(model_id)
        info = self._get("/api/show", params={"name": name})
        details = info.get("details", {}) or {}
        model_info = info.get("model_info", {}) or {}
        arch = ""
        for key in model_info:
            if key.endswith(".block_count"):
                arch = key[: -len(".block_count")]
                break
        out = {
            "id": model_id,
            "name": name,
            "architecture": arch or details.get("family", ""),
            "family": details.get("family", ""),
            "parameter_size": details.get("parameter_size", ""),
            "quantization": details.get("quantization_level", ""),
            "format": details.get("format", ""),
            "context_length": model_info.get(f"{arch}.context_length"),
            "n_layers": model_info.get(f"{arch}.block_count"),
            "hidden_size": model_info.get(f"{arch}.embedding_length"),
            "n_heads": model_info.get(f"{arch}.attention.head_count"),
            "n_kv_heads": model_info.get(f"{arch}.attention.head_count_kv"),
            "capabilities": CAPS.to_dict(),
            "template": (info.get("template") or "")[:2000],
            "modelfile": (info.get("modelfile") or "")[:2000],
        }
        card = self._card(name)
        if card is not None:
            out["gguf"] = card.to_dict()
        return out

    def _card(self, name: str):
        blob = ollama_blob_for(name)
        if blob is None:
            return None
        try:
            card, _ = read_gguf(blob, with_tokenizer=False)
            return card
        except Exception:
            return None

    def _tokenizer(self, name: str) -> GGUFTokenizer | None:
        if name in self._tok_cache:
            return self._tok_cache[name]
        blob = ollama_blob_for(name)
        if blob is None:
            return None
        try:
            card, tok = read_gguf(blob, with_tokenizer=True)
            if tok is not None:
                self._tok_cache[name] = tok
            return tok
        except Exception:
            return None

    # -- tokenise -----------------------------------------------------------
    def tokenize(self, model_id: str, text: str) -> list[TokenRecord]:
        name = _strip_prefix(model_id)
        tok = self._tokenizer(name)
        if tok is None:
            raise BackendError(
                f"could not find the GGUF blob for {name} under {ollama_root()}; "
                "token-level detail needs the file on disk."
            )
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

    # -- run ----------------------------------------------------------------
    def run(
        self,
        model_id: str,
        prompt: str,
        params: RunParams | None = None,
        on_event: EventFn | None = None,
    ) -> Trace:
        params = params or RunParams()
        name = _strip_prefix(model_id)
        card = self._card(name)
        tok = self._tokenizer(name)

        trace = Trace(
            model_id=model_id,
            model_name=name,
            backend=self.name,
            prompt=prompt,
            rendered_prompt=prompt,
            template="raw" if params.raw_prompt else "server-side",
            params=params.to_dict(),
            capabilities=CAPS,
        )

        if tok is not None:
            for i, rec in enumerate(tok.explain(prompt, add_bos=False)):
                trace.tokens.append(
                    TokenRecord(
                        index=i,
                        id=rec["id"],
                        text=rec["text"],
                        piece=rec["piece"],
                        bytes=rec["bytes"],
                        n_bytes=rec["n_bytes"],
                        special=rec["special"],
                        type=rec["type"],
                        source="prompt",
                    )
                )
            trace.notes.append(
                "Prompt tokens were produced by nayan from the model's own GGUF vocabulary. "
                "Ollama adds its chat template around them, so the server's prompt_eval_count is the authority."
            )
        else:
            trace.capabilities.tokenizer = "estimated"
            trace.notes.append("GGUF blob not found on disk, so prompt tokens are not shown.")

        options: dict[str, Any] = {
            "temperature": params.temperature,
            # Ollama treats -1 as "generate until the model stops"
            "num_predict": params.max_new_tokens if params.max_new_tokens > 0 else -1,
        }
        if params.top_p < 1.0:
            options["top_p"] = params.top_p
        if params.top_k:
            options["top_k"] = params.top_k
        if params.min_p:
            options["min_p"] = params.min_p
        if params.seed is not None:
            options["seed"] = params.seed
        if params.ctx:
            options["num_ctx"] = params.ctx
        if params.temperature <= 0:
            options["temperature"] = 0.0
            options["seed"] = params.seed if params.seed is not None else 0

        payload: dict[str, Any] = {
            "model": name,
            "prompt": prompt,
            "stream": True,
            "options": options,
            "logprobs": True,
            "top_logprobs": max(params.max_candidates, 5),
        }
        if params.raw_prompt:
            payload["raw"] = True
        if params.system:
            payload["system"] = params.system

        self._emit(on_event, "tokenized", tokens=[t.to_dict() for t in trace.tokens])

        started = time.perf_counter()
        chunks: list[dict] = []
        try:
            chunks = list(self._stream(payload))
        except BackendError as exc:
            if "logprobs" in str(exc).lower() or "400" in str(exc):
                payload.pop("logprobs", None)
                payload.pop("top_logprobs", None)
                trace.notes.append("This Ollama build rejected logprobs; reran without them.")
                chunks = list(self._stream(payload))
            else:
                raise

        final = chunks[-1] if chunks else {}
        generated_chunks = [c for c in chunks if c.get("response")]

        # server-reported timings, in nanoseconds
        prompt_eval_ns = int(final.get("prompt_eval_duration") or 0)
        eval_ns = int(final.get("eval_duration") or 0)
        prompt_count = int(final.get("prompt_eval_count") or len(trace.tokens))
        eval_count = int(final.get("eval_count") or len(generated_chunks))

        trace.prefill.n_tokens = prompt_count
        trace.prefill.duration_ms = round(prompt_eval_ns / 1e6, 2) if prompt_eval_ns else None
        trace.prefill.tokens_per_sec = (
            round(prompt_count / (prompt_eval_ns / 1e9), 2) if prompt_eval_ns else None
        )

        kv_bytes = 0
        if card is not None:
            seq = prompt_count + eval_count
            mem = estimate_gguf(card, seq, params.ctx or card.context_length)
            mem.notes.append(
                "KV cache size is computed from the GGUF architecture "
                f"({card.n_layers} layers x {card.n_kv_heads} kv-heads x {card.head_dim} head-dim); "
                "Ollama does not expose the tensors themselves."
            )
            mem.rss_bytes = rss_bytes()
            trace.memory = mem.to_dict()
            trace.model_card = card.to_dict()
            kv_bytes = mem.kv_bytes
            trace.prefill.kv_bytes = int(mem.kv_bytes_per_token * prompt_count)

        # build one DecodeStep per streamed token
        t_cursor = started
        for i, chunk in enumerate(generated_chunks):
            text = chunk.get("response", "")
            lp = chunk.get("logprobs") or []
            record = lp[0] if lp else {}
            cands: list[Candidate] = []
            tops = record.get("top_logprobs") or []
            for rank, cand in enumerate(tops[: params.max_candidates]):
                cands.append(
                    Candidate(
                        id=-1,
                        text=cand.get("token", ""),
                        logprob=round(float(cand.get("logprob", 0.0)), 4),
                        prob=round(_exp(cand.get("logprob", 0.0)), 6),
                        rank=rank,
                    )
                )
            if not cands:
                cands = [
                    Candidate(
                        id=-1,
                        text=text,
                        logprob=round(float(record.get("logprob", 0.0)), 4),
                        prob=round(_exp(record.get("logprob", 0.0)), 6),
                        rank=0,
                    )
                ]
            for c in cands:
                c.chosen = c.text == record.get("token", text)
            if not any(c.chosen for c in cands) and cands:
                cands[0].chosen = True

            tok_text = record.get("token", text)
            chosen = TokenRecord(
                index=len(trace.tokens),
                id=-1,
                text=text,
                piece=tok_text,
                bytes=list(tok_text.encode("utf-8")),
                n_bytes=len(tok_text.encode("utf-8")),
                logprob=round(float(record.get("logprob", 0.0)), 4),
                prob=round(_exp(record.get("logprob", 0.0)), 6),
                source="generated",
            )
            trace.tokens.append(chosen)
            step_ms = (eval_ns / 1e6 / max(len(generated_chunks), 1)) if eval_ns else None
            st = DecodeStep(
                step=i,
                position=prompt_count + i,
                input_token=None,
                candidates=cands,
                chosen=chosen,
                sampling=SamplingTrace(
                    temperature=params.temperature,
                    top_k=params.top_k,
                    top_p=params.top_p,
                    seed=params.seed,
                    method="greedy" if params.temperature <= 0 else "sample",
                    notes=[
                        "Sampling happened inside Ollama; only the resulting logprobs are visible."
                    ],
                ),
                kv_tokens=prompt_count + i + 1,
                kv_bytes=kv_bytes,
                duration_ms=round(step_ms, 2) if step_ms else None,
                tokens_per_sec=round(eval_count / (eval_ns / 1e9), 2) if eval_ns else None,
            )
            trace.steps.append(st)
            self._emit(on_event, "step", **st.to_dict())

        trace.output_text = "".join(c.get("response", "") for c in generated_chunks)
        if trace.steps:
            trace.prefill.first_token = trace.steps[0].chosen
            trace.prefill.candidates = list(trace.steps[0].candidates)

        trace.timing = {
            "total_ms": round((time.perf_counter() - started) * 1000, 2),
            "prefill_ms": trace.prefill.duration_ms,
            "decode_ms": round(eval_ns / 1e6, 2) if eval_ns else None,
            "load_ms": round(int(final.get("load_duration") or 0) / 1e6, 2),
            "prompt_tokens": prompt_count,
            "generated_tokens": eval_count,
            "decode_tokens_per_sec": round(eval_count / (eval_ns / 1e9), 2) if eval_ns else None,
        }
        trace.notes.append(
            "Attention, hidden states and per-layer predictions are not available from Ollama's API. "
            "For those, open the same model with the transformers backend or download safetensors weights."
        )
        self._emit(on_event, "done", trace_id=trace.id, output=trace.output_text)
        return trace

    def _stream(self, payload: dict) -> Iterator[dict]:
        import httpx

        try:
            with httpx.Client(base_url=self.host, timeout=self.timeout) as c:
                with c.stream("POST", "/api/generate", json=payload) as r:
                    if r.status_code >= 400:
                        body = r.read().decode("utf-8", "replace")
                        raise BackendError(f"Ollama /api/generate -> {r.status_code}: {body[:400]}")
                    for line in r.iter_lines():
                        if not line:
                            continue
                        try:
                            yield json.loads(line)
                        except ValueError:
                            continue
        except BackendError:
            raise
        except Exception as exc:
            raise BackendError(f"Ollama stream failed: {exc}") from exc


def _strip_prefix(model_id: str) -> str:
    for prefix in ("ollama:",):
        if model_id.startswith(prefix):
            return model_id[len(prefix) :]
    return model_id


def _exp(x: Any) -> float:
    import math

    try:
        return math.exp(float(x))
    except Exception:
        return 0.0
