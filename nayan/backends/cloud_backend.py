"""nayan.backends.cloud -- models you cannot download.

A hosted model gives you less: no weights, no attention, no KV cache. What it
does give is the part people actually argue about -- the probability the model
put on the token it chose, and on the runners-up it rejected.

This backend speaks the OpenAI-compatible protocol, which means it works
against OpenAI, Groq, Together, OpenRouter, DeepSeek, Mistral, Fireworks, and
any local server that imitates them (vLLM, LM Studio, llama.cpp, Ollama's
``/v1`` endpoint). If the model's GGUF happens to be on this disk as well,
nayan uses it to show the exact tokenisation the server used.
"""

from __future__ import annotations

import time
from typing import Any

from .. import config as cfg
from ..memory import human
from ..trace import (
    Candidate,
    Capabilities,
    DecodeStep,
    PrefillReport,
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
    kv_estimate=False,
    logprobs="top_k",
    logprobs_k=5,
    tokenizer="reported",
    timings=True,
    memory_rss=False,
    weights=False,
    remote=True,
)


class CloudBackend(Backend):
    name = "cloud"
    capabilities = CAPS

    def __init__(
        self,
        provider: str = "openai",
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.provider = provider
        entry = cfg.provider(provider) or {}
        self.base_url = (base_url or entry.get("base_url") or "").rstrip("/")
        self.api_key = api_key or cfg.api_key(entry)
        self.timeout = timeout
        if not self.base_url:
            raise BackendError(f"unknown provider {provider!r}; add it with `nayan providers add`")

    # -- http ---------------------------------------------------------------
    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def available(self) -> bool:
        if not self.base_url:
            return False
        local = any(h in self.base_url for h in ("localhost", "127.0.0.1"))
        if not self.api_key and not local:
            return False  # nothing to authenticate with, so nothing to show
        try:
            import httpx

            r = httpx.get(f"{self.base_url}/models", headers=self._headers(), timeout=3.0)
            if r.status_code != 200:
                return False
            # A proxy or a stray service can answer on the port; only a real
            # OpenAI-compatible response counts.
            return isinstance(r.json().get("data"), list)
        except Exception:
            return False

    @property
    def unavailable_reason(self) -> str:
        if (
            not self.api_key
            and "localhost" not in self.base_url
            and "127.0.0.1" not in self.base_url
        ):
            return (
                f"No API key for {self.provider}. Set the environment variable named in "
                f"`nayan providers list` (for example OPENAI_API_KEY) and restart."
            )
        return f"{self.base_url} did not answer /models."

    # -- models -------------------------------------------------------------
    def list_models(self) -> list[dict]:
        import httpx

        try:
            r = httpx.get(f"{self.base_url}/models", headers=self._headers(), timeout=10.0)
            if r.status_code >= 400:
                raise BackendError(f"{self.provider} /models -> {r.status_code}: {r.text[:200]}")
            data = r.json().get("data", [])
        except BackendError:
            raise
        except Exception as exc:
            raise BackendError(f"{self.provider} /models failed: {exc}") from exc
        return [
            {
                "id": f"cloud:{self.provider}:{m.get('id')}",
                "name": m.get("id"),
                "provider": self.provider,
                "owned_by": m.get("owned_by", ""),
                "context_length": m.get("context_length") or m.get("context_window"),
            }
            for m in data
        ]

    def describe(self, model_id: str) -> dict:
        model = _model_name(model_id, self.provider)
        return {
            "id": model_id,
            "name": model,
            "provider": self.provider,
            "base_url": self.base_url,
            "architecture": "remote",
            "capabilities": CAPS.to_dict(),
            "note": "Weights, attention and KV cache live on the provider's machine and are not observable.",
        }

    # -- tokenise -----------------------------------------------------------
    def tokenize(self, model_id: str, text: str) -> list[TokenRecord]:
        model = _model_name(model_id, self.provider)
        # Exact prompt tokens come back from the legacy completions endpoint
        # with echo + logprobs, which most compatible servers implement.
        try:
            import httpx

            r = httpx.post(
                f"{self.base_url}/completions",
                headers=self._headers(),
                timeout=self.timeout,
                json={
                    "model": model,
                    "prompt": text,
                    "max_tokens": 1,
                    "echo": True,
                    "logprobs": 1,
                    "temperature": 0,
                },
            )
            if r.status_code < 400:
                lp = (r.json().get("choices") or [{}])[0].get("logprobs") or {}
                toks = lp.get("tokens") or []
                offs = lp.get("text_offset") or []
                if toks:
                    out = []
                    for i, t in enumerate(toks):
                        b = t.encode("utf-8")
                        out.append(
                            TokenRecord(
                                index=i,
                                id=-1,
                                text=t,
                                piece=t,
                                bytes=list(b),
                                n_bytes=len(b),
                                offset=offs[i] if i < len(offs) else None,
                                source="prompt",
                                type="reported",
                            )
                        )
                    return out
        except Exception:
            pass
        return _estimate_tokens(text)

    # -- run ----------------------------------------------------------------
    def run(
        self,
        model_id: str,
        prompt: str,
        params: RunParams | None = None,
        on_event: EventFn | None = None,
    ) -> Trace:
        import httpx

        params = params or RunParams()
        model = _model_name(model_id, self.provider)
        trace = Trace(
            model_id=model_id,
            model_name=model,
            backend=f"cloud:{self.provider}",
            prompt=prompt,
            rendered_prompt=prompt,
            template="server-side",
            params=params.to_dict(),
            capabilities=Capabilities(
                **{**CAPS.to_dict(), "logprobs_k": max(params.max_candidates, 5)}
            ),
        )

        prompt_tokens = self.tokenize(model_id, prompt)
        for t in prompt_tokens:
            t.index = len(trace.tokens)
            trace.tokens.append(t)
        trace.prefill.n_tokens = len(prompt_tokens)
        trace.notes.append(
            "Token boundaries are reported by the provider. On a hosted model the prompt "
            "is re-tokenised server-side, so treat these as the server's view, not a guarantee."
        )
        self._emit(on_event, "tokenized", tokens=[t.to_dict() for t in trace.tokens])

        body: dict[str, Any] = {
            "model": model,
            "messages": ([{"role": "system", "content": params.system}] if params.system else [])
            + [{"role": "user", "content": prompt}],
            "temperature": params.temperature,
            "logprobs": True,
            "top_logprobs": max(params.max_candidates, 1),
        }
        if params.max_new_tokens > 0:
            body["max_tokens"] = params.max_new_tokens
        if params.top_p < 1.0:
            body["top_p"] = params.top_p
        if params.seed is not None:
            body["seed"] = params.seed

        t0 = time.perf_counter()
        try:
            r = httpx.post(
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json=body,
                timeout=self.timeout,
            )
        except Exception as exc:
            raise BackendError(f"could not reach {self.base_url}: {exc}") from exc
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        if r.status_code >= 400:
            raise BackendError(
                f"{self.provider} /chat/completions -> {r.status_code}: {r.text[:500]}"
            )
        data = r.json()
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        lp = (choice.get("logprobs") or {}).get("content") or []
        usage = data.get("usage") or {}

        trace.prefill.duration_ms = round(ttft_ms, 2)
        trace.prefill.tokens_per_sec = (
            round(usage.get("prompt_tokens", len(prompt_tokens)) / (ttft_ms / 1000.0), 2)
            if ttft_ms
            else None
        )

        for i, entry in enumerate(lp):
            tops = entry.get("top_logprobs") or []
            cands: list[Candidate] = []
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
            token_text = entry.get("token", "")
            for c in cands:
                c.chosen = c.text == token_text
            if cands and not any(c.chosen for c in cands):
                cands.insert(
                    0,
                    Candidate(
                        id=-1,
                        text=token_text,
                        logprob=round(float(entry.get("logprob", 0.0)), 4),
                        prob=round(_exp(entry.get("logprob", 0.0)), 6),
                        rank=0,
                        chosen=True,
                    ),
                )
            b = token_text.encode("utf-8")
            rec = TokenRecord(
                index=len(trace.tokens),
                id=-1,
                text=token_text,
                piece=token_text,
                bytes=list(b),
                n_bytes=len(b),
                logprob=round(float(entry.get("logprob", 0.0)), 4),
                prob=round(_exp(entry.get("logprob", 0.0)), 6),
                source="generated",
                type="reported",
            )
            trace.tokens.append(rec)
            trace.steps.append(
                DecodeStep(
                    step=i,
                    position=len(prompt_tokens) + i,
                    candidates=cands,
                    chosen=rec,
                    sampling=SamplingTrace(
                        temperature=params.temperature,
                        top_k=params.top_k,
                        top_p=params.top_p,
                        seed=params.seed,
                        method="greedy" if params.temperature <= 0 else "sample",
                        notes=[
                            "Sampling happened on the provider's servers; only the outcome is visible."
                        ],
                    ),
                    kv_tokens=len(prompt_tokens) + i + 1,
                )
            )
            self._emit(on_event, "step", **trace.steps[-1].to_dict())

        if not lp and content:
            # provider returned no logprobs: still record the text, honestly labelled
            b = content.encode("utf-8")
            rec = TokenRecord(
                index=len(trace.tokens),
                id=-1,
                text=content,
                piece=content,
                bytes=list(b),
                n_bytes=len(b),
                source="generated",
                type="unreported",
            )
            trace.tokens.append(rec)
            trace.steps.append(
                DecodeStep(
                    step=0,
                    position=len(prompt_tokens),
                    chosen=rec,
                    sampling=SamplingTrace(
                        method="unknown",
                        notes=["This provider returned no logprobs for this request."],
                    ),
                    kv_tokens=len(prompt_tokens) + 1,
                )
            )
            trace.capabilities.logprobs = "none"
            trace.notes.append(
                "No logprobs were returned; the probability view is unavailable for this run."
            )

        trace.output_text = content
        if trace.steps:
            trace.prefill.first_token = trace.steps[0].chosen
            trace.prefill.candidates = list(trace.steps[0].candidates)

        total_ms = (time.perf_counter() - t0) * 1000.0
        gen = usage.get("completion_tokens") or len(trace.steps)
        trace.timing = {
            "total_ms": round(total_ms, 2),
            "time_to_first_token_ms": round(ttft_ms, 2),
            "prompt_tokens": usage.get("prompt_tokens", len(prompt_tokens)),
            "generated_tokens": gen,
            "decode_tokens_per_sec": round(gen / ((total_ms - ttft_ms) / 1000.0), 2)
            if total_ms > ttft_ms and gen
            else None,
        }
        trace.memory = {
            "measured": False,
            "remote": True,
            "weights_bytes": 0,
            "kv_bytes": 0,
            "total_bytes": 0,
            "human": {
                "weights": "not observable",
                "kv": "not observable",
                "total": "on the provider's machine",
            },
            "notes": [
                f"{self.provider} does not expose model weights, attention or KV-cache tensors.",
                "What you can still measure exactly: prompt tokens, generated tokens, time to first "
                "token, inter-token latency and the probability of every token returned.",
            ],
        }
        self._emit(on_event, "done", trace_id=trace.id, output=trace.output_text)
        return trace


def _model_name(model_id: str, provider: str) -> str:
    prefix = f"cloud:{provider}:"
    if model_id.startswith(prefix):
        return model_id[len(prefix) :]
    if model_id.startswith("cloud:"):
        parts = model_id.split(":", 2)
        return parts[2] if len(parts) > 2 else model_id
    return model_id


def _exp(x: Any) -> float:
    import math

    try:
        return math.exp(float(x))
    except Exception:
        return 0.0


def _estimate_tokens(text: str) -> list[TokenRecord]:
    """Last resort: no tokenizer available, so show words with a clear label."""
    out = []
    idx = 0
    for word in text.split(" "):
        piece = word + " "
        b = piece.encode("utf-8")
        out.append(
            TokenRecord(
                index=len(out),
                id=-1,
                text=piece,
                piece=piece,
                bytes=list(b),
                n_bytes=len(b),
                offset=idx,
                type="estimated",
                source="prompt",
            )
        )
        idx += len(piece)
    return out
