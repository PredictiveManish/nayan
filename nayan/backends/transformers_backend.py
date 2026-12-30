"""nayan.backends.transformers -- the deep view.

Loads a model with its real weights, then stops treating it as a black box.
For every forward pass we keep the three things a normal inference call throws
away: the attention weights of every head, the residual stream after every
block, and the KV cache as actual tensors you can measure to the byte.

That is what makes the logit lens possible: re-project an intermediate layer
through the final norm and the unembedding, and you can read what the model
*would* have said if it stopped thinking at layer 12.
"""

from __future__ import annotations

import math
import os
import threading
import time
from pathlib import Path
from typing import Any

from ..memory import estimate_torch, human, rss_bytes
from ..trace import (
    Candidate,
    Capabilities,
    DecodeStep,
    LayerSnapshot,
    PrefillReport,
    SamplingTrace,
    TokenRecord,
    Trace,
    entropy_bits,
)
from .base import Backend, BackendError, EventFn, RunParams

#: how many decode steps keep full attention + hidden-state capture
_DEEP_DECODE_STEPS = int(os.environ.get("NAYAN_DEEP_DECODE_STEPS", "0"))

#: a loaded model nobody has used for this long is dropped (seconds)
_IDLE_SECONDS = float(os.environ.get("NAYAN_MODEL_IDLE_SECONDS", "180"))

CAPS = Capabilities(
    attention=True,
    hidden_states=True,
    logit_lens=True,
    kv_tensors=True,
    kv_estimate=True,
    logprobs="full",
    logprobs_k=0,
    tokenizer="exact",
    timings=True,
    memory_rss=True,
    weights=True,
    remote=False,
)


class _Rng:
    """Tiny deterministic RNG so a seed reproduces a run exactly."""

    def __init__(self, seed: int | None = None) -> None:
        import random

        self._r = random.Random(seed)
        self.seed = seed

    def random(self) -> float:
        return self._r.random()


class TransformersBackend(Backend):
    name = "transformers"
    capabilities = CAPS

    def __init__(self) -> None:
        self._cache: dict[str, tuple] = {}
        # Watching a model must not mean holding it forever: a loaded model is
        # the largest thing this process owns, and the user may well be running
        # the same model in Ollama next door. Idle models are dropped.
        self._lock = threading.Lock()
        self._busy = 0
        self._last_used: dict[str, float] = {}
        self._reaper: threading.Thread | None = None

    # -- availability -------------------------------------------------------
    def available(self) -> bool:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401

            return True
        except Exception:
            return False

    @property
    def unavailable_reason(self) -> str:
        return "torch and transformers are not installed. Run:\n  pip install 'nayan[deep]'"

    # -- loading ------------------------------------------------------------
    def _resolve(self, model_id: str) -> str:
        if model_id.startswith("hf:"):
            from ..discovery import hf_snapshot_for

            repo = model_id[3:]
            snap = hf_snapshot_for(repo)
            # Prefer the local snapshot: it is instant and works offline.
            return str(snap) if snap is not None else repo
        if model_id.startswith("gguf:"):
            raise BackendError(
                "GGUF files cannot be opened layer-by-layer by transformers. "
                "Use the ollama backend for this model, or download the safetensors "
                "weights from the Hub for the deep view."
            )
        return model_id

    def load(self, model_id: str):
        """Load (and cache) a model + tokenizer. Returns (model, tokenizer, info)."""
        if model_id in self._cache:
            return self._cache[model_id]

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except Exception as exc:
            raise BackendError(self.unavailable_reason) from exc

        ref = self._resolve(model_id)
        is_local = ref != model_id and Path(ref).is_dir()
        want_attn = True
        dtype_name = os.environ.get("NAYAN_DTYPE", "").lower()
        device = self._device()
        if dtype_name == "float32":
            dtype = torch.float32
        elif dtype_name == "float16":
            dtype = torch.float16
        elif dtype_name == "bfloat16":
            dtype = torch.bfloat16
        else:
            dtype = torch.float32 if device == "cpu" else torch.bfloat16

        threads = int(os.environ.get("NAYAN_THREADS", "0") or 0)
        if threads:
            torch.set_num_threads(threads)

        local_kw = {"local_files_only": True} if is_local else {}
        loaders = [
            dict(dtype=dtype, attn_implementation="eager", **local_kw),
            dict(dtype=dtype, **local_kw),
        ]
        last: Exception | None = None
        for kwargs in loaders:
            try:
                tok = AutoTokenizer.from_pretrained(ref, **local_kw)
                model = AutoModelForCausalLM.from_pretrained(ref, **kwargs)
                break
            except Exception as exc:
                last = exc
        else:
            detail = str(last) or type(last).__name__
            hint = ""
            if isinstance(last, MemoryError):
                hint = (
                    " -- the machine ran out of memory while loading the weights. "
                    "Try a smaller model, a smaller dtype (NAYAN_DTYPE=float16), "
                    "or close other applications."
                )
            raise BackendError(f"could not load {ref}: {detail}{hint}") from last

        model.eval()
        try:
            model.to(device)
        except Exception:
            device = "cpu"

        info = {
            "path": str(ref),
            "device": device,
            "dtype": str(dtype).replace("torch.", ""),
            "attn_implementation": getattr(model.config, "_attn_implementation", "unknown"),
            "n_parameters": sum(p.numel() for p in model.parameters()),
        }
        with self._lock:
            self._cache[model_id] = (model, tok, info)
            self._last_used[model_id] = time.time()
        self._start_reaper()
        return self._cache[model_id]

    # -- idle eviction ------------------------------------------------------
    def _start_reaper(self) -> None:
        if self._reaper is not None and self._reaper.is_alive():
            return
        interval = max(5.0, min(_IDLE_SECONDS / 4, 30.0))

        def loop() -> None:
            while True:
                time.sleep(interval)
                try:
                    self._reap_once()
                except Exception:
                    pass

        self._reaper = threading.Thread(target=loop, name="nayan-model-reaper", daemon=True)
        self._reaper.start()

    def _reap_once(self) -> list[str]:
        """Drop models nobody has touched for a while. Returns what went."""
        if self._busy:
            return []
        now = time.time()
        gone: list[str] = []
        with self._lock:
            for model_id, seen in list(self._last_used.items()):
                if now - seen >= _IDLE_SECONDS and model_id in self._cache:
                    self._cache.pop(model_id, None)
                    self._last_used.pop(model_id, None)
                    gone.append(model_id)
        if gone:
            import gc

            gc.collect()
            _return_memory()
        return gone

    def loaded(self) -> list[str]:
        with self._lock:
            return [k for k in self._cache if not k.startswith("tok:")]

    #: filled the first time torch is actually imported; None means "not yet"
    _device_cache: str | None = None

    @classmethod
    def _device(cls) -> str:
        if cls._device_cache is not None:
            return cls._device_cache
        try:
            import torch

            if torch.cuda.is_available():
                cls._device_cache = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                cls._device_cache = "mps"
            else:
                cls._device_cache = "cpu"
        except Exception:
            cls._device_cache = "cpu"
        return cls._device_cache

    @classmethod
    def _peek_device(cls) -> str:
        """Never import torch just to answer a question about it."""
        import sys

        if "torch" in sys.modules:
            return cls._device()
        return cls._device_cache or "auto"

    def list_models(self) -> list:
        from ..discovery import scan_hf_cache

        return scan_hf_cache()

    def describe(self, model_id: str) -> dict:
        """Architecture from the config file -- no weights are loaded.

        Reading 500 MB of tensors to answer "how many layers?" would make the
        dashboard feel broken, so this path stays cheap unless the model is
        already in memory.
        """
        ref = self._resolve(model_id)
        cfgd = _read_config(ref)
        cached = self._cache.get(model_id)
        info = cached[2] if cached else {}

        n_layers = int(cfgd.get("num_hidden_layers") or cfgd.get("n_layer") or 0)
        n_heads = int(cfgd.get("num_attention_heads") or cfgd.get("n_head") or 0)
        hidden = int(cfgd.get("hidden_size") or cfgd.get("n_embd") or 0)
        n_kv = int(cfgd.get("num_key_value_heads") or n_heads or 0)
        head_dim = int(cfgd.get("head_dim") or (hidden // n_heads if n_heads else 0))
        archs = cfgd.get("architectures") or []
        params = info.get("n_parameters") or _params_from_disk(ref)

        return {
            "id": model_id,
            "name": cfgd.get("_name_or_path") or ref,
            "architecture": archs[0] if archs else cfgd.get("model_type", ""),
            "n_layers": n_layers,
            "hidden_size": hidden,
            "n_heads": n_heads,
            "n_kv_heads": n_kv,
            "head_dim": head_dim,
            "vocab_size": int(cfgd.get("vocab_size") or 0),
            "context_length": int(cfgd.get("max_position_embeddings") or 0),
            "ffn_size": int(cfgd.get("intermediate_size") or cfgd.get("n_inner") or 0),
            "params": params,
            "bits_per_weight": _bits_per_weight(cfgd, params),
            "tensor_bytes": int(params * (_bits_per_weight(cfgd, params) or 16) / 8),
            "dtype": info.get("dtype") or str(cfgd.get("torch_dtype") or cfgd.get("dtype") or "?"),
            "device": info.get("device") or self._peek_device(),
            "attn_implementation": info.get("attn_implementation") or "eager (set on load)",
            "path": str(ref),
            "loaded": bool(cached),
            "capabilities": CAPS.to_dict(),
        }

    def load_tokenizer(self, model_id: str):
        """Tokenizer only. No tensors, no GPU, milliseconds not minutes."""
        key = "tok:" + model_id
        if key in self._cache:
            return self._cache[key][1]
        try:
            from transformers import AutoTokenizer
        except Exception as exc:
            raise BackendError(self.unavailable_reason) from exc
        try:
            tok = AutoTokenizer.from_pretrained(self._resolve(model_id))
        except Exception as exc:
            raise BackendError(f"could not load the tokenizer for {model_id}: {exc}") from exc
        self._cache[key] = (None, tok, {"tokenizer_only": True})
        return tok

    # -- tokenising ---------------------------------------------------------
    def tokenize(self, model_id: str, text: str) -> list[TokenRecord]:
        tok = self.load_tokenizer(model_id)
        enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
        ids = enc["input_ids"]
        offsets = enc.get("offset_mapping") or [(0, 0)] * len(ids)
        out = []
        for i, tid in enumerate(ids):
            raw = tok.convert_ids_to_tokens(tid)
            piece = raw if isinstance(raw, str) else str(raw)
            piece_bytes = piece.encode("utf-8")
            out.append(
                TokenRecord(
                    index=i,
                    id=int(tid),
                    text=tok.decode([tid], skip_special_tokens=False),
                    piece=piece,
                    bytes=list(piece_bytes),
                    n_bytes=len(piece_bytes),
                    special=bool(tid in (tok.all_special_ids or [])),
                    offset=offsets[i][0] if i < len(offsets) else None,  # type: ignore[arg-type]
                )
            )
        return out

    # -- prompt -------------------------------------------------------------
    def _render(self, tok, prompt: str, params: RunParams) -> tuple[str, str]:
        if params.raw_prompt or not getattr(tok, "chat_template", None):
            return prompt, "raw"
        messages = []
        if params.system:
            messages.append({"role": "system", "content": params.system})
        messages.append({"role": "user", "content": prompt})
        try:
            return tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            ), "chat"
        except Exception:
            return prompt, "raw"

    # -- the run ------------------------------------------------------------
    def run(
        self,
        model_id: str,
        prompt: str,
        params: RunParams | None = None,
        on_event: EventFn | None = None,
    ) -> Trace:
        params = params or RunParams()
        try:
            import torch
        except Exception as exc:
            raise BackendError(self.unavailable_reason) from exc

        model, tok, info = self.load(model_id)
        with self._lock:
            self._busy += 1
            self._last_used[model_id] = time.time()
        try:
            return self._run_locked(model_id, model, tok, info, prompt, params, on_event)
        finally:
            with self._lock:
                self._busy -= 1
                self._last_used[model_id] = time.time()

    def _run_locked(self, model_id, model, tok, info, prompt, params, on_event):
        import torch

        cfg = model.config
        n_layers = int(getattr(cfg, "num_hidden_layers", 0))
        n_heads = int(getattr(cfg, "num_attention_heads", 0))
        n_kv = int(getattr(cfg, "num_key_value_heads", n_heads) or n_heads)
        hidden = int(getattr(cfg, "hidden_size", 0))
        head_dim = int(getattr(cfg, "head_dim", 0) or (hidden // n_heads if n_heads else 0))

        rendered, template = self._render(tok, prompt, params)
        trace = Trace(
            model_id=model_id,
            # the friendly id, not the resolved cache path
            model_name=(model_id[3:] if model_id.startswith("hf:") else model_id),
            backend=self.name,
            prompt=prompt,
            rendered_prompt=rendered,
            template=template,
            params=params.to_dict(),
            capabilities=CAPS,
        )
        trace.notes.append(
            "Attention requires eager attention; nayan loaded the model with attn_implementation='eager'."
        )

        enc = tok(rendered, return_offsets_mapping=True, add_special_tokens=False)
        ids = list(enc["input_ids"])
        if not ids:
            raise BackendError("the prompt tokenised to zero tokens")
        offsets = enc.get("offset_mapping") or [(0, 0)] * len(ids)

        for i, tid in enumerate(ids):
            piece = tok.convert_ids_to_tokens(tid)
            piece = piece if isinstance(piece, str) else str(piece)
            pb = piece.encode("utf-8")
            trace.tokens.append(
                TokenRecord(
                    index=i,
                    id=int(tid),
                    text=tok.decode([tid], skip_special_tokens=False),
                    piece=piece,
                    bytes=list(pb),
                    n_bytes=len(pb),
                    special=bool(tid in (tok.all_special_ids or [])),
                    source="prompt",
                )
            )

        eos_ids = self._eos_ids(model, tok)
        final_norm = _find_final_norm(model)
        lm_head = model.get_output_embeddings()
        embed = model.get_input_embeddings()

        self._emit(
            on_event,
            "tokenized",
            tokens=[t.to_dict() for t in trace.tokens],
            rendered=rendered,
            template=template,
        )

        # ---------------- prefill ----------------
        from transformers import DynamicCache

        cache = DynamicCache()
        rng = _Rng(params.seed)
        input_ids = torch.tensor([ids], dtype=torch.long, device=info["device"])

        run_t0 = time.perf_counter()
        t0 = run_t0
        with torch.no_grad():
            out = _forward(
                model,
                input_ids,
                cache,
                output_attentions=params.capture_attention,
                output_hidden_states=True,
            )
        prefill_ms = (time.perf_counter() - t0) * 1000.0

        trace.prefill = PrefillReport(
            n_tokens=len(ids),
            duration_ms=round(prefill_ms, 2),
            tokens_per_sec=round(len(ids) / (prefill_ms / 1000.0), 2) if prefill_ms else None,
            kv_bytes=_cache_bytes(cache),
        )
        self._emit(
            on_event,
            "prefill",
            prefill=trace.prefill.to_dict(),
            context_window=int(getattr(cfg, "max_position_embeddings", 0) or 0),
        )

        if params.capture_attention and out.attentions:
            trace.prefill.attention = _attention_payload(out.attentions, trace.tokens, limit=256)
            trace.prefill.layers = _layer_snapshots(
                out.hidden_states,
                out.attentions,
                final_norm,
                lm_head,
                trace.tokens,
                params.max_candidates,
                decode=_dec(tok),
            )
        else:
            trace.prefill.layers = _layer_snapshots(
                out.hidden_states,
                None,
                final_norm,
                lm_head,
                trace.tokens,
                params.max_candidates,
                decode=_dec(tok),
            )

        # first token comes from the prefill pass itself
        logits = out.logits[0, -1].float()
        step0 = self._make_step(
            0,
            len(ids),
            None,
            logits,
            params,
            rng,
            tok,
            trace,
            kv_tokens=len(ids),
            kv_bytes=trace.prefill.kv_bytes,
            duration_ms=None,
        )
        trace.prefill.candidates = list(step0.candidates)
        trace.prefill.first_token = step0.chosen
        trace.tokens.append(step0.chosen)
        trace.steps.append(step0)
        self._emit(on_event, "step", **step0.to_dict())

        # How far can we go? The context window is the only real wall: past it
        # there are no positions left to put a token in.
        ctx = int(getattr(cfg, "max_position_embeddings", 0) or 0)
        budget = max(1, ctx - len(ids)) if ctx else 4096
        ceiling = params.max_new_tokens if params.max_new_tokens > 0 else budget
        limit = min(ceiling, budget)
        stop_reason = "max_tokens" if params.max_new_tokens > 0 and ceiling < budget else "context"
        if limit <= 1:
            trace.notes.append(
                f"The prompt already fills {len(ids)} of the model's {ctx} positions, so there is "
                "no room to generate. Raise the context or shorten the prompt."
            )

        if step0.chosen.id in eos_ids and params.stop_at_eos:
            trace.output_text = ""
            stop_reason = "eos"
        else:
            for step in range(1, limit):
                if trace.steps[-1].chosen.id in eos_ids and params.stop_at_eos:
                    stop_reason = "eos"
                    break
                last_id = trace.steps[-1].chosen.id
                t0 = time.perf_counter()
                with torch.no_grad():
                    # Materialising attention for every decode step costs far
                    # more than it shows. Keep the first few, then just decode.
                    deep = step <= _DEEP_DECODE_STEPS
                    out = _forward(
                        model,
                        torch.tensor([[last_id]], dtype=torch.long, device=info["device"]),
                        cache,
                        output_attentions=params.capture_attention and deep,
                        output_hidden_states=params.capture_layers and deep,
                        logits_to_keep=1,
                    )
                dt = (time.perf_counter() - t0) * 1000.0
                kv_bytes = _cache_bytes(cache)
                logits = out.logits[0, -1].float()
                kv_tokens = len(ids) + step
                st = self._make_step(
                    step,
                    kv_tokens,
                    trace.steps[-1].chosen,
                    logits,
                    params,
                    rng,
                    tok,
                    trace,
                    kv_tokens=kv_tokens,
                    kv_bytes=kv_bytes,
                    duration_ms=round(dt, 2),
                )
                if params.capture_layers and step <= _DEEP_DECODE_STEPS and out.attentions:
                    st.layers = _layer_snapshots(
                        out.hidden_states,
                        out.attentions,
                        final_norm,
                        lm_head,
                        trace.tokens,
                        params.max_candidates,
                        decode=_dec(tok),
                    )
                trace.tokens.append(st.chosen)
                trace.steps.append(st)
                self._emit(on_event, "step", **st.to_dict())

        generated = [t for t in trace.tokens if t.source == "generated"]
        trace.output_text = "".join(t.text for t in generated)

        # ---------------- accounting ----------------
        seq_len = len(trace.tokens)
        mem = estimate_torch(model, seq_len, params.ctx or None)
        mem.rss_bytes = rss_bytes()
        mem.notes.append(
            f"Measured from live tensors: {human(mem.weights_bytes)} of weights in {info['dtype']} "
            f"on {info['device']}."
        )
        mem.notes.append(
            f"KV cache grows by exactly {human(mem.kv_bytes_per_token)} per generated token."
        )
        trace.memory = mem.to_dict()
        trace.model_card = self.describe(model_id)

        decode_ms = sum(s.duration_ms or 0 for s in trace.steps[1:])
        wall_ms = (time.perf_counter() - run_t0) * 1000.0
        trace.timing = {
            "stop_reason": stop_reason,
            "context_window": ctx,
            "prefill_ms": round(prefill_ms, 2),
            "decode_ms": round(decode_ms, 2),
            "total_ms": round(wall_ms, 2),
            "decode_steps": len(trace.steps),
            "decode_tokens_per_sec": round((len(trace.steps) - 1) / (decode_ms / 1000.0), 2)
            if decode_ms > 0 and len(trace.steps) > 1
            else None,
        }
        trace.notes.append(
            "Logit lens applies the model's own final norm and unembedding to each layer's "
            "output, so layer L should reproduce the model's real prediction exactly."
        )
        if _DEEP_DECODE_STEPS > 0 and len(trace.steps) > _DEEP_DECODE_STEPS:
            trace.notes.append(
                f"Per-layer attention and hidden states are recorded for the first "
                f"{_DEEP_DECODE_STEPS} generated tokens only; after that the run keeps the "
                "candidates and timing for every token but skips that capture, which is what "
                "makes long generations fast."
            )
        elif len(trace.steps) > 1:
            trace.notes.append(
                "Per-layer attention and hidden states are captured on the prompt prefill pass; "
                "decode steps record candidates and timing without materialising full attention "
                "matrices on every token."
            )
        self._emit(on_event, "done", trace_id=trace.id, output=trace.output_text)
        return trace

    # -- one decision -------------------------------------------------------
    def _make_step(
        self,
        step: int,
        position: int,
        input_token: TokenRecord | None,
        logits,
        params: RunParams,
        rng: _Rng,
        tok,
        trace: Trace,
        kv_tokens: int,
        kv_bytes: int,
        duration_ms: float | None,
    ) -> DecodeStep:
        import torch

        probs_full = torch.softmax(logits, dim=-1)
        vocab_size = int(logits.shape[-1])
        sampling = SamplingTrace(
            temperature=params.temperature,
            top_k=params.top_k,
            top_p=params.top_p,
            min_p=params.min_p,
            seed=params.seed,
            vocab_size=vocab_size,
        )

        if params.temperature <= 0:
            sampling.method = "greedy"
            chosen_id = int(torch.argmax(logits).item())
            sampling.kept_after_top_k = 1
            sampling.kept_after_top_p = 1
            sampling.mass_kept = float(probs_full[chosen_id].item())
            sampling.entropy_bits = round(float(_tensor_entropy_bits(probs_full).item()), 4)
            sampling.notes.append("temperature=0, so the argmax wins with no randomness.")
            kept_ids = [chosen_id]
        else:
            sampling.method = "sample"
            scaled = logits / params.temperature
            probs = torch.softmax(scaled, dim=-1)
            sampling.entropy_bits = round(float(_tensor_entropy_bits(probs).item()), 4)

            order = torch.argsort(probs, descending=True)
            keep = torch.ones_like(probs, dtype=torch.bool)
            if params.top_k and params.top_k > 0:
                keep[order[params.top_k :]] = False
                sampling.kept_after_top_k = int(keep.sum().item())
                sampling.notes.append(
                    f"top_k={params.top_k} dropped the {vocab_size - params.top_k:,} least likely tokens."
                )
            else:
                sampling.kept_after_top_k = vocab_size

            if params.min_p and params.min_p > 0:
                thresh = params.min_p * probs.max()
                keep &= probs >= thresh
                sampling.notes.append(
                    f"min_p={params.min_p} removed tokens below {float(thresh):.4f} probability."
                )

            if params.top_p < 1.0:
                sorted_probs = probs[order]
                cum = torch.cumsum(sorted_probs, dim=0)
                cutoff = (
                    int(
                        torch.searchsorted(
                            cum, torch.tensor(params.top_p, device=cum.device)
                        ).item()
                    )
                    + 1
                )
                cutoff = min(max(cutoff, 1), vocab_size)
                keep_p = torch.zeros_like(probs, dtype=torch.bool)
                keep_p[order[:cutoff]] = True
                keep &= keep_p
                sampling.notes.append(
                    f"top_p={params.top_p} kept the smallest set of tokens whose probabilities "
                    f"sum to {params.top_p} ({cutoff} tokens)."
                )

            probs = probs * keep
            total = float(probs.sum().item())
            sampling.mass_kept = total
            sampling.kept_after_top_p = int((probs > 0).sum().item())
            probs = probs / total if total > 0 else probs_full
            draw = rng.random()
            sampling.rng_draw = round(draw, 6)
            cum = torch.cumsum(probs, dim=0)
            chosen_id = int(torch.searchsorted(cum, torch.tensor(draw, device=cum.device)).item())
            chosen_id = min(chosen_id, vocab_size - 1)
            sampling.cum_prob_at_choice = round(float(cum[chosen_id].item()), 6)
            kept_ids = torch.nonzero(probs, as_tuple=False).flatten().tolist()

        top_probs, top_ids = torch.topk(probs_full, k=min(params.max_candidates, vocab_size))
        candidates = []
        kept_set = set(kept_ids if isinstance(kept_ids, list) else [])
        for rank, (tid, p) in enumerate(zip(top_ids.tolist(), top_probs.tolist())):
            candidates.append(
                Candidate(
                    id=int(tid),
                    text=tok.decode([tid], skip_special_tokens=False),
                    logit=round(float(logits[tid].item()), 4),
                    logprob=round(math.log(max(p, 1e-12)), 4),
                    prob=round(float(p), 6),
                    rank=rank,
                    kept=(tid in kept_set) if params.temperature > 0 else (tid == chosen_id),
                    chosen=(tid == chosen_id),
                )
            )

        chosen_text = tok.decode([chosen_id], skip_special_tokens=False)
        piece = tok.convert_ids_to_tokens(chosen_id)
        piece = piece if isinstance(piece, str) else str(piece)
        pb = piece.encode("utf-8")
        chosen = TokenRecord(
            index=len(trace.tokens),
            id=int(chosen_id),
            text=chosen_text,
            piece=piece,
            bytes=list(pb),
            n_bytes=len(pb),
            special=bool(chosen_id in (tok.all_special_ids or [])),
            logprob=round(math.log(max(float(probs_full[chosen_id].item()), 1e-12)), 4),
            prob=round(float(probs_full[chosen_id].item()), 6),
            source="generated",
        )

        return DecodeStep(
            step=step,
            position=position,
            input_token=input_token,
            candidates=candidates,
            chosen=chosen,
            sampling=sampling,
            kv_tokens=kv_tokens,
            kv_bytes=kv_bytes,
            duration_ms=duration_ms,
            tokens_per_sec=round(1000.0 / duration_ms, 2) if duration_ms else None,
        )

    @staticmethod
    def _eos_ids(model, tok) -> set[int]:
        ids: set[int] = set()
        for src in (getattr(model, "generation_config", None), model.config):
            v = getattr(src, "eos_token_id", None) if src is not None else None
            if isinstance(v, int):
                ids.add(v)
            elif isinstance(v, (list, tuple)):
                ids.update(int(x) for x in v)
        if getattr(tok, "eos_token_id", None):
            ids.add(int(tok.eos_token_id))
        return ids


# ---------------------------------------------------------------------------
# helpers over the tensors
# ---------------------------------------------------------------------------
def _forward(model, input_ids, cache, **kwargs):
    """One forward pass, tolerating the cache kwarg rename in transformers v5."""
    attempts = [
        dict(cache=cache, use_cache=True, **kwargs),
        dict(past_key_values=cache, use_cache=True, **kwargs),
        dict(
            cache=cache,
            use_cache=True,
            **{k: v for k, v in kwargs.items() if k != "logits_to_keep"},
        ),
        dict(
            past_key_values=cache,
            use_cache=True,
            **{k: v for k, v in kwargs.items() if k != "logits_to_keep"},
        ),
    ]
    last: Exception | None = None
    for kw in attempts:
        try:
            return model(input_ids=input_ids, **kw)
        except TypeError as exc:
            last = exc
    raise last if last else RuntimeError("forward pass failed")


def _read_config(ref: str) -> dict:
    """Config as a dict, from a local folder or straight from the Hub."""
    import json
    from pathlib import Path

    path = Path(str(ref))
    if path.is_dir() and (path / "config.json").is_file():
        try:
            return json.loads((path / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(ref)
        return cfg.to_dict()
    except Exception:
        return {}


def _bits_per_weight(cfgd: dict, params: int) -> float | None:
    """Effective bits per weight for the file on disk (not the loaded dtype)."""
    if not params:
        return None
    dtype = str(cfgd.get("torch_dtype") or cfgd.get("dtype") or "").replace("torch.", "")
    bits = {"float32": 32, "float16": 16, "bfloat16": 16, "float8_e4m3fn": 8, "float8_e5m2": 8}.get(
        dtype
    )
    return float(bits) if bits else None


def _params_from_disk(ref: str) -> int:
    """Count parameters from safetensors headers, without loading them."""
    from pathlib import Path
    from ..discovery import safetensors_summary

    path = Path(str(ref))
    if not path.is_dir():
        return 0
    total = 0
    for shard in path.glob("*.safetensors"):
        params, _ = safetensors_summary(shard)
        total += params
    return total


def _return_memory() -> None:
    """Give freed pages back to the operating system.

    CPython frees the objects, but glibc keeps the arenas, so RSS stays high and
    the machine still looks busy. malloc_trim is the Linux way to hand them back.
    """
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass  # not glibc, or not Linux: nothing to do


def _dec(tok):
    """Single-token decoder, tolerant of odd tokenizer signatures."""

    def decode(token_id):
        try:
            return tok.decode([int(token_id)], skip_special_tokens=False)
        except Exception:
            return ""

    return decode


def _find_final_norm(model):
    base = getattr(model, "model", None) or model
    for attr in ("norm", "ln_f", "final_layernorm", "final_norm"):
        mod = getattr(base, attr, None)
        if mod is not None and hasattr(mod, "weight"):
            return mod
    return None


def _cache_bytes(cache) -> int:
    total = 0
    try:
        layers = getattr(cache, "layers", None)
        if layers is not None:
            for layer in layers:
                for tensor in (getattr(layer, "keys", None), getattr(layer, "values", None)):
                    if tensor is not None:
                        total += tensor.numel() * tensor.element_size()
            return total
    except Exception:
        pass
    for attr in ("key_cache", "value_cache"):
        for t in getattr(cache, attr, []) or []:
            if t is not None:
                total += t.numel() * t.element_size()
    return total


def _tensor_entropy_bits(probs):
    """Vectorized Shannon entropy (base 2) over the last dimension."""
    import torch

    p = probs.float()
    log_p = torch.where(p > 0, torch.log2(p.clamp_min(1e-12)), torch.zeros_like(p))
    return -(p * log_p).sum(dim=-1)


def _layer_snapshots(
    hidden_states,
    attentions,
    final_norm,
    lm_head,
    tokens: list[TokenRecord],
    max_candidates: int,
    decode=None,
) -> list[LayerSnapshot]:
    """One snapshot per block: how much it moved the state, what it looked at,
    and what it would have predicted on its own."""
    import torch

    if not hidden_states:
        return []
    n_layers = len(attentions) if attentions else max(len(hidden_states) - 1, 0)
    snaps: list[LayerSnapshot] = []
    prev_norm = None

    # Batch final_norm + lm_head once across all layers instead of n_layers serial calls.
    batched_probs = None
    batched_logits = None
    if n_layers > 0 and lm_head is not None and final_norm is not None:
        with torch.no_grad():
            if n_layers > 1:
                inter = torch.stack(
                    [hidden_states[i + 1][0, -1] for i in range(n_layers - 1)], dim=0
                )
                normed_inter = final_norm(inter.unsqueeze(0)).squeeze(0)
                all_x = torch.cat([normed_inter, hidden_states[-1][0, -1].unsqueeze(0)], dim=0)
            else:
                all_x = hidden_states[-1][0, -1].unsqueeze(0)
            batched_logits = lm_head(all_x.unsqueeze(0))[0].float()
            batched_probs = torch.softmax(batched_logits, dim=-1)
            k_top = min(5, batched_probs.shape[-1])
            top_all = torch.topk(batched_probs, k=k_top, dim=-1)
            top_ids_all = top_all.indices.tolist()
            top_probs_all = top_all.values.tolist()
            top_logits_all = torch.gather(batched_logits, -1, top_all.indices).tolist()

    for i in range(n_layers):
        snap = LayerSnapshot(layer=i)
        h = hidden_states[i + 1] if i + 1 < len(hidden_states) else hidden_states[-1]
        last = h[0, -1]
        snap.hidden_norm = round(float(torch.linalg.vector_norm(last.float())), 4)
        if i > 0 and i < len(hidden_states):
            prev = hidden_states[i][0, -1]
            snap.hidden_delta = round(float(torch.linalg.vector_norm((last - prev).float())), 4)
        elif prev_norm is not None:
            snap.hidden_delta = round(abs(snap.hidden_norm - prev_norm), 4)
        prev_norm = snap.hidden_norm

        if attentions and i < len(attentions):
            attn = attentions[i]  # (batch, heads, q, kv)
            row = attn[0, :, -1, :].float()  # attention of the newest token
            _, keys = row.shape
            ent = [round(float(v), 4) for v in _tensor_entropy_bits(row).tolist()]
            snap.head_entropy = ent
            snap.attn_entropy_bits = round(sum(ent) / len(ent), 4) if ent else None
            mean_row = row.mean(dim=0)
            snap.attn_max_weight = round(float(row.max()), 4)
            k = min(6, keys)
            top = torch.topk(mean_row, k=k)
            for pos, w in zip(top.indices.tolist(), top.values.tolist()):
                snap.attn_top.append(
                    {
                        "position": int(pos),
                        "weight": round(float(w), 4),
                        "token": tokens[pos].text if pos < len(tokens) else "",
                    }
                )
            peak = int(torch.argmax(mean_row).item())
            snap.attn_peak_token = tokens[peak].text if peak < len(tokens) else ""

        # logit lens
        if batched_probs is not None:
            snap.logit_lens = [
                {
                    "id": int(t),
                    "prob": round(float(p), 6),
                    "logit": round(float(l), 4),
                    "text": decode(t) if decode else "",
                }
                for t, p, l in zip(top_ids_all[i], top_probs_all[i], top_logits_all[i])
            ]
        snaps.append(snap)
    return snaps


def _attention_payload(attentions, tokens: list[TokenRecord], limit: int = 256) -> dict:
    """Full attention matrices for the last query position -- the heatmap."""
    import torch

    n_keys = int(attentions[0].shape[-1])
    if n_keys > limit:  # keep the payload sane on long prompts
        start = n_keys - limit
    else:
        start = 0
    rows: list[list[list[float]]] = []
    entropies: list[list[float]] = []
    peak = {"weight": -1.0, "layer": 0, "head": 0, "position": 0, "token": ""}

    for li, attn in enumerate(attentions):
        a = attn[0, :, -1, start:].float()  # (heads, kept keys)
        rows.append(torch.round(a * 10000.0).div(10000.0).tolist())
        entropies.append([round(float(v), 4) for v in _tensor_entropy_bits(a).tolist()])
        flat_max = float(a.max())
        if flat_max > peak["weight"]:
            idx = int(torch.argmax(a).item())
            h = idx // a.shape[-1]
            p = idx % a.shape[-1]
            abs_pos = p + start
            peak = {
                "weight": round(flat_max, 4),
                "layer": li,
                "head": h,
                "position": abs_pos,
                "token": tokens[abs_pos].text if abs_pos < len(tokens) else "",
            }

    return {
        "tokens": [t.text for t in tokens[start:]],
        "key_offset": start,
        "n_layers": len(rows),
        "n_heads": len(rows[0]) if rows else 0,
        "n_keys": n_keys - start,
        "query_position": len(tokens) - 1,
        "rows": rows,
        "entropy": entropies,
        "peak": peak,
        "mean_entropy_bits": round(
            sum(sum(e) for e in entropies) / max(sum(len(e) for e in entropies), 1), 4
        )
        if entropies
        else None,
    }
