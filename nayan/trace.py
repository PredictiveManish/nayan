"""nayan.trace -- the decision ledger.

One schema, filled by every backend. A cloud endpoint can only fill the
sampling half; a local model with real weights fills all of it. Every trace
carries a ``capabilities`` block so the UI can say "this backend cannot see
attention" instead of drawing an empty panel and letting you guess why.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Iterator


@dataclass
class Capabilities:
    """What a backend can actually observe. Never assume -- ask."""

    attention: bool = False  # per-head attention weights
    hidden_states: bool = False  # residual stream per layer
    logit_lens: bool = False  # what each layer alone would predict
    kv_tensors: bool = False  # real KV-cache tensors, byte-accurate
    kv_estimate: bool = False  # KV size computed from architecture
    logprobs: str = "none"  # "full" | "top_k" | "none"
    logprobs_k: int = 0
    tokenizer: str = "unknown"  # "exact" | "reported" | "estimated"
    timings: bool = False  # real prefill/decode split
    memory_rss: bool = False
    weights: bool = False  # weight bytes known
    remote: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TokenRecord:
    index: int
    id: int
    text: str
    piece: str = ""
    bytes: list[int] = field(default_factory=list)
    n_bytes: int = 0
    special: bool = False
    type: str = "normal"
    logprob: float | None = None
    prob: float | None = None
    source: str = "prompt"  # "prompt" | "generated"
    offset: int | None = None  # character offset in the source text
    embedding_norm: float | None = None
    embedding_preview: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Candidate:
    id: int
    text: str
    logit: float | None = None
    logprob: float | None = None
    prob: float | None = None
    rank: int = 0
    kept: bool = True  # survived temperature / top-k / top-p
    chosen: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SamplingTrace:
    """The exact filtering path from 50,000 logits to one token."""

    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0
    seed: int | None = None
    method: str = "sample"
    vocab_size: int = 0
    kept_after_top_k: int = 0
    kept_after_top_p: int = 0
    mass_kept: float = 0.0
    rng_draw: float | None = None
    entropy_bits: float | None = None
    cum_prob_at_choice: float | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class LayerSnapshot:
    """One transformer block's contribution to the next-token decision."""

    layer: int
    hidden_norm: float | None = None
    hidden_delta: float | None = None
    attn_entropy_bits: float | None = None
    attn_max_weight: float | None = None
    attn_top: list[dict] = field(default_factory=list)
    attn_peak_token: str | None = None
    logit_lens: list[dict] = field(default_factory=list)
    head_entropy: list[float] = field(default_factory=list)
    mlp_norm: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DecodeStep:
    """One generated token: everything that led to it."""

    step: int
    position: int
    input_token: TokenRecord | None = None
    candidates: list[Candidate] = field(default_factory=list)
    chosen: TokenRecord | None = None
    sampling: SamplingTrace | None = None
    layers: list[LayerSnapshot] = field(default_factory=list)
    kv_tokens: int = 0
    kv_bytes: int = 0
    duration_ms: float | None = None
    tokens_per_sec: float | None = None
    attention: dict | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["input_token"] = self.input_token.to_dict() if self.input_token else None
        d["chosen"] = self.chosen.to_dict() if self.chosen else None
        d["candidates"] = [c.to_dict() for c in self.candidates]
        d["layers"] = [l.to_dict() for l in self.layers]
        d["sampling"] = self.sampling.to_dict() if self.sampling else None
        return d


@dataclass
class PrefillReport:
    """The whole prompt in one forward pass -- the expensive part."""

    n_tokens: int = 0
    duration_ms: float | None = None
    tokens_per_sec: float | None = None
    layers: list[LayerSnapshot] = field(default_factory=list)
    attention: dict | None = None
    kv_bytes: int = 0
    first_token: TokenRecord | None = None
    candidates: list[Candidate] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "n_tokens": self.n_tokens,
            "duration_ms": self.duration_ms,
            "tokens_per_sec": self.tokens_per_sec,
            "layers": [l.to_dict() for l in self.layers],
            "attention": self.attention,
            "kv_bytes": self.kv_bytes,
            "first_token": self.first_token.to_dict() if self.first_token else None,
            "candidates": [c.to_dict() if hasattr(c, "to_dict") else c for c in self.candidates],
        }


@dataclass
class Trace:
    """A complete, replayable record of one inference run."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: float = field(default_factory=time.time)
    model_id: str = ""
    model_name: str = ""
    backend: str = ""
    prompt: str = ""
    rendered_prompt: str = ""
    template: str = ""
    params: dict = field(default_factory=dict)
    capabilities: Capabilities = field(default_factory=Capabilities)
    tokens: list[TokenRecord] = field(default_factory=list)
    prefill: PrefillReport = field(default_factory=PrefillReport)
    steps: list[DecodeStep] = field(default_factory=list)
    output_text: str = ""
    memory: dict | None = None
    model_card: dict | None = None
    timing: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    error: str | None = None

    # -- derived ------------------------------------------------------------
    @property
    def generated(self) -> list[TokenRecord]:
        return [t for t in self.tokens if t.source == "generated"]

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "created_at": self.created_at,
            "model_id": self.model_id,
            "model_name": self.model_name,
            "backend": self.backend,
            "prompt": self.prompt,
            "rendered_prompt": self.rendered_prompt,
            "template": self.template,
            "params": self.params,
            "capabilities": self.capabilities.to_dict(),
            "tokens": [t.to_dict() for t in self.tokens],
            "prefill": self.prefill.to_dict(),
            "steps": [s.to_dict() for s in self.steps],
            "output_text": self.output_text,
            "memory": self.memory,
            "model_card": self.model_card,
            "timing": self.timing,
            "notes": self.notes,
            "error": self.error,
        }

    def to_json(self, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=_json_default)

    # -- narrative ----------------------------------------------------------
    def narrative(self) -> str:
        """A plain-English walkthrough of what this run did, for the CLI."""
        out: list[str] = []
        c = self.capabilities
        out.append(f"model      {self.model_name}  [{self.backend}]")
        out.append(
            f"prompt     {len(self.tokens) - len(self.generated)} tokens -> "
            f"{len(self.generated)} generated"
        )
        if self.prefill.duration_ms is not None:
            out.append(
                f"prefill    {self.prefill.n_tokens} tokens in {self.prefill.duration_ms:.1f} ms"
                f"  ({self.prefill.tokens_per_sec:.1f} tok/s)"
            )
        out.append(
            f"tokenizer  {c.tokenizer}   attention: {'yes' if c.attention else 'no'}"
            f"   logit lens: {'yes' if c.logit_lens else 'no'}"
        )
        reason = (self.timing or {}).get("stop_reason")
        if reason:
            why = {
                "eos": "the model emitted its end token",
                "context": "the context window is full",
                "max_tokens": "the token ceiling was reached",
                "cancelled": "stopped early",
            }.get(reason, reason)
            out.append(f"stopped    {why}")
        if self.memory:
            h = self.memory.get("human", {})
            out.append(
                f"memory     weights {h.get('weights')} + kv {h.get('kv')} "
                f"= {h.get('total')} at {self.memory.get('seq_len')} tokens"
            )
        if self.prefill.attention:
            peak = self.prefill.attention.get("peak")
            if peak:
                out.append(
                    f"attention  layer {peak['layer']} head {peak['head']} peaks on "
                    f"position {peak['position']} ({peak['token']!r}) at {peak['weight']:.2f}"
                )
        for s in self.steps:
            if s.chosen:
                others = [c for c in s.candidates if not c.chosen]
                top = others[0] if others else None
                alt = (
                    f"  (runner-up {top.text!r} {top.prob:.1%})"
                    if top and top.prob is not None
                    else ""
                )
                p = f"{s.chosen.prob:.1%}" if s.chosen.prob is not None else "?"
                out.append(
                    f"  step {s.step:>2}  pos {s.position:>3}  {s.chosen.text!r:<18} p={p}{alt}"
                )
        return "\n".join(out)


def _json_default(o: Any):
    try:
        return o.item()  # numpy scalars
    except Exception:
        return str(o)


class Ledger:
    """Append-only JSONL event stream, so a long run is readable as it happens."""

    def __init__(self, path: str | None = None) -> None:
        self.path = path
        self._f = open(path, "w", encoding="utf-8") if path else None
        self.events: list[dict] = []

    def emit(self, kind: str, **payload: Any) -> dict:
        ev = {"t": round(time.time(), 4), "kind": kind, **payload}
        self.events.append(ev)
        if self._f:
            self._f.write(json.dumps(ev, default=_json_default) + "\n")
            self._f.flush()
        return ev

    def close(self) -> None:
        if self._f:
            self._f.close()
            self._f = None

    def __enter__(self) -> "Ledger":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def softmax(xs: Iterable[float]) -> list[float]:
    import math

    xs = list(xs)
    if not xs:
        return []
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def entropy_bits(probs: Iterable[float]) -> float:
    """Shannon entropy -- how undecided the model is, in bits."""
    import math

    total = 0.0
    for p in probs:
        if p > 1e-12:
            total -= p * math.log2(p)
    return total
