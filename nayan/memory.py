"""nayan.memory -- where every byte goes.

The KV cache is the single most misunderstood number in local inference, and it
is pure arithmetic once you know the architecture. This module does that
arithmetic explicitly, shows the formula with the model's own numbers
substituted, and separates the four pools that actually compete for memory:

    weights      the model file, resident and read-only
    kv cache     grows with every token you generate, per layer, per head
    activations  one forward pass of scratch space (grows with prompt length)
    overhead     runtime, allocator and graph buffers
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

DTYPE_BYTES = {
    "fp32": 4,
    "f32": 4,
    "float32": 4,
    "fp16": 2,
    "f16": 2,
    "float16": 2,
    "bf16": 2,
    "bfloat16": 2,
    "q8_0": 1,
    "int8": 1,
    "fp8": 1,
}

MB = 1024 * 1024


def human(n: float | int | None) -> str:
    """Format a byte count the way a human reads it."""
    if n is None:
        return "n/a"
    n = float(n)
    if abs(n) < 1024:
        return f"{n:.0f} B"
    for unit in ("KB", "MB", "GB", "TB"):
        n /= 1024
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.2f} {unit}" if abs(n) < 100 else f"{n:.0f} {unit}"
    return f"{n:.2f} TB"


def kv_bytes_per_token(
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    dtype: str = "fp16",
    layer_seq_caps: list[int] | None = None,
) -> int:
    """Bytes added to the KV cache by one more token.

    Each layer stores one key vector and one value vector per KV head, each of
    ``head_dim`` elements, in ``dtype``:

        per_token = 2 * layers * kv_heads * head_dim * bytes_per_element

    Sliding-window layers (Mistral, Gemma-2/3, Phi-3) cap their own history, so
    ``layer_seq_caps`` lets a layer stop growing at its window size.
    """
    bpe = DTYPE_BYTES.get(str(dtype).lower(), 2)
    per_layer = 2 * n_kv_heads * head_dim * bpe
    if layer_seq_caps:
        # a layer whose window is already full adds nothing to the cache
        return sum(per_layer for cap in layer_seq_caps if cap > 0)
    return n_layers * per_layer


def kv_cache_bytes(
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    seq_len: int,
    dtype: str = "fp16",
    window: int | None = None,
) -> int:
    """Total KV-cache bytes for ``seq_len`` tokens resident in context."""
    bpe = DTYPE_BYTES.get(str(dtype).lower(), 2)
    per_token = 2 * n_layers * n_kv_heads * head_dim * bpe
    if window:
        # tokens older than the window are evicted per layer
        live = min(seq_len, window)
        return per_token * live
    return per_token * seq_len


@dataclass
class Pool:
    name: str
    bytes: int
    detail: str = ""
    pct: float = 0.0

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "bytes": self.bytes,
            "human": human(self.bytes),
            "detail": self.detail,
            "pct": round(self.pct, 2),
        }


@dataclass
class MemoryReport:
    """A full accounting of one model at one context length."""

    weights_bytes: int = 0
    kv_bytes: int = 0
    activation_bytes: int = 0
    overhead_bytes: int = 0
    rss_bytes: int | None = None
    seq_len: int = 0
    ctx_len: int = 0
    kv_bytes_per_token: int = 0
    kv_dtype: str = "fp16"
    n_layers: int = 0
    n_kv_heads: int = 0
    head_dim: int = 0
    params: int = 0
    formula: str = ""
    per_layer_kv: list[dict] = field(default_factory=list)
    weight_breakdown: dict[str, dict] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    measured: bool = False

    @property
    def total_bytes(self) -> int:
        return self.weights_bytes + self.kv_bytes + self.activation_bytes + self.overhead_bytes

    def pools(self) -> list[Pool]:
        total = max(self.total_bytes, 1)
        pools = [
            Pool(
                "weights",
                self.weights_bytes,
                "model file, resident",
                100 * self.weights_bytes / total,
            ),
            Pool(
                "kv cache",
                self.kv_bytes,
                f"{self.seq_len} tokens x {human(self.kv_bytes_per_token)}",
                100 * self.kv_bytes / total,
            ),
            Pool(
                "activations",
                self.activation_bytes,
                "forward-pass scratch",
                100 * self.activation_bytes / total,
            ),
            Pool(
                "overhead",
                self.overhead_bytes,
                "runtime + graph buffers",
                100 * self.overhead_bytes / total,
            ),
        ]
        return pools

    def to_dict(self) -> dict:
        return {
            "weights_bytes": self.weights_bytes,
            "kv_bytes": self.kv_bytes,
            "activation_bytes": self.activation_bytes,
            "overhead_bytes": self.overhead_bytes,
            "total_bytes": self.total_bytes,
            "rss_bytes": self.rss_bytes,
            "seq_len": self.seq_len,
            "ctx_len": self.ctx_len,
            "kv_bytes_per_token": self.kv_bytes_per_token,
            "kv_dtype": self.kv_dtype,
            "n_layers": self.n_layers,
            "n_kv_heads": self.n_kv_heads,
            "head_dim": self.head_dim,
            "params": self.params,
            "formula": self.formula,
            "per_layer_kv": self.per_layer_kv,
            "weight_breakdown": self.weight_breakdown,
            "notes": self.notes,
            "measured": self.measured,
            "pools": [p.to_dict() for p in self.pools()],
            "human": {
                "weights": human(self.weights_bytes),
                "kv": human(self.kv_bytes),
                "activations": human(self.activation_bytes),
                "overhead": human(self.overhead_bytes),
                "total": human(self.total_bytes),
                "rss": human(self.rss_bytes) if self.rss_bytes else None,
                "kv_per_token": human(self.kv_bytes_per_token),
                "kv_at_ctx": human(
                    kv_cache_bytes(
                        self.n_layers, self.n_kv_heads, self.head_dim, self.ctx_len, self.kv_dtype
                    )
                ),
            },
        }


def estimate_gguf(
    card, seq_len: int, ctx_len: int | None = None, kv_dtype: str = "fp16"
) -> MemoryReport:
    """Memory accounting for a GGUF file, straight from its tensor table."""
    ctx_len = ctx_len or card.context_length or seq_len
    bpe = DTYPE_BYTES.get(kv_dtype.lower(), 2)
    per_token = 2 * card.n_layers * card.n_kv_heads * card.head_dim * bpe

    # llama.cpp pads the context allocation to whole cells and keeps one
    # compute buffer per graph; 5% is a good empirical allowance.
    overhead = int(card.tensor_bytes * 0.02)

    rep = MemoryReport(
        weights_bytes=card.tensor_bytes,
        kv_bytes=per_token * seq_len,
        kv_bytes_per_token=per_token,
        kv_dtype=kv_dtype,
        seq_len=seq_len,
        ctx_len=ctx_len,
        n_layers=card.n_layers,
        n_kv_heads=card.n_kv_heads,
        head_dim=card.head_dim,
        params=card.params,
        activation_bytes=0,
        overhead_bytes=overhead,
        weight_breakdown=card.tensors_by_role(),
        measured=False,
    )
    rep.formula = (
        f"2 (K and V) x {card.n_layers} layers x {card.n_kv_heads} kv-heads x "
        f"{card.head_dim} head-dim x {bpe} B x {seq_len} tokens = {human(rep.kv_bytes)}"
    )
    rep.per_layer_kv = [
        {
            "layer": i,
            "bytes": 2 * card.n_kv_heads * card.head_dim * bpe * seq_len,
            "k_bytes": card.n_kv_heads * card.head_dim * bpe * seq_len,
            "v_bytes": card.n_kv_heads * card.head_dim * bpe * seq_len,
            "shape": [card.n_kv_heads, seq_len, card.head_dim],
        }
        for i in range(card.n_layers)
    ]
    if card.n_kv_heads == card.n_heads:
        rep.notes.append(
            f"Multi-head attention: all {card.n_heads} heads keep their own KV, so the cache is at its largest."
        )
    else:
        ratio = card.n_heads / max(card.n_kv_heads, 1)
        rep.notes.append(
            f"Grouped-query attention: {card.n_heads} query heads share {card.n_kv_heads} KV heads "
            f"({ratio:.1f}x smaller cache than MHA)."
        )
    if ctx_len and ctx_len != seq_len:
        rep.notes.append(
            f"At the full {ctx_len}-token context this cache would be "
            f"{human(kv_cache_bytes(card.n_layers, card.n_kv_heads, card.head_dim, ctx_len, kv_dtype))}."
        )
    return rep


def estimate_torch(model, seq_len: int, ctx_len: int | None = None) -> MemoryReport:
    """Memory accounting for a loaded torch model, measured not guessed."""
    cfg = model.config
    n_layers = int(getattr(cfg, "num_hidden_layers", 0))
    n_heads = int(getattr(cfg, "num_attention_heads", 0))
    n_kv_heads = int(getattr(cfg, "num_key_value_heads", n_heads) or n_heads)
    hidden = int(getattr(cfg, "hidden_size", 0))
    head_dim = int(getattr(cfg, "head_dim", 0) or (hidden // n_heads if n_heads else 0))

    weights = 0
    breakdown: dict[str, dict] = {}
    for name, p in model.named_parameters():
        b = p.numel() * p.element_size()
        weights += b
        role = _role(name)
        slot = breakdown.setdefault(role, {"count": 0, "bytes": 0, "elements": 0})
        slot["count"] += 1
        slot["bytes"] += b
        slot["elements"] += p.numel()

    bpe = 4
    if len(list(model.parameters())) > 0:
        bpe = next(model.parameters()).element_size()

    per_token = 2 * n_layers * n_kv_heads * head_dim * bpe
    ctx_len = ctx_len or int(getattr(cfg, "max_position_embeddings", seq_len))

    rep = MemoryReport(
        weights_bytes=weights,
        kv_bytes=per_token * seq_len,
        kv_bytes_per_token=per_token,
        kv_dtype={2: "fp16", 4: "fp32"}.get(bpe, f"{bpe}B"),
        seq_len=seq_len,
        ctx_len=ctx_len,
        n_layers=n_layers,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        params=sum(p.numel() for p in model.parameters()),
        activation_bytes=_activation_estimate(hidden, seq_len, bpe),
        weight_breakdown=breakdown,
        measured=True,
    )
    rep.formula = (
        f"2 (K and V) x {n_layers} layers x {n_kv_heads} kv-heads x {head_dim} head-dim "
        f"x {bpe} B x {seq_len} tokens = {human(rep.kv_bytes)}"
    )
    rep.per_layer_kv = [
        {
            "layer": i,
            "bytes": 2 * n_kv_heads * head_dim * bpe * seq_len,
            "k_bytes": n_kv_heads * head_dim * bpe * seq_len,
            "v_bytes": n_kv_heads * head_dim * bpe * seq_len,
            "shape": [n_kv_heads, seq_len, head_dim],
        }
        for i in range(n_layers)
    ]
    return rep


def _activation_estimate(hidden: int, seq_len: int, bpe: int) -> int:
    """Rough scratch-space estimate for one forward pass.

    Dominated by the attention score matrix (heads x seq x seq) plus the MLP
    intermediate. Only matters for very long prompts.
    """
    return int(hidden * seq_len * bpe * 8)


def _role(name: str) -> str:
    n = name
    for needle, role in (
        ("embed_tokens", "embedding"),
        ("wte", "embedding"),
        ("lm_head", "lm_head"),
        ("q_proj", "attn.q"),
        ("k_proj", "attn.k"),
        ("v_proj", "attn.v"),
        ("o_proj", "attn.out"),
        ("gate_proj", "mlp.gate"),
        ("up_proj", "mlp.up"),
        ("down_proj", "mlp.down"),
        ("norm", "norm"),
    ):
        if needle in n:
            return role
    return "other"


def rss_bytes() -> int | None:
    """Resident memory of this process, if psutil is available."""
    try:
        import psutil  # type: ignore

        return int(psutil.Process().memory_info().rss)
    except Exception:
        return None


def from_card(card: dict[str, Any], seq_len: int, kv_dtype: str = "fp16") -> MemoryReport:
    """Rebuild a report from a serialised model card (used by the API)."""

    class _C:
        pass

    c = _C()
    for k in (
        "n_layers",
        "n_kv_heads",
        "head_dim",
        "params",
        "tensor_bytes",
        "context_length",
        "n_heads",
    ):
        setattr(c, k, card.get(k) or 0)
    c.tensors_by_role = lambda: card.get("tensors_by_role", {})
    rep = estimate_gguf(c, seq_len, card.get("context_length"), kv_dtype)
    if not rep.weights_bytes and card.get("tensor_bytes"):
        rep.weights_bytes = int(card["tensor_bytes"])
    return rep
