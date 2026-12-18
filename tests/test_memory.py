"""The KV-cache arithmetic -- the numbers people actually plan hardware with."""

import pytest

from nayan.gguf import read_gguf
from nayan.memory import (
    estimate_gguf,
    human,
    kv_bytes_per_token,
    kv_cache_bytes,
)


def test_formula_matches_textbook():
    # 32 layers, 8 kv heads, 128 head-dim, fp16, 4096 tokens
    expected = 2 * 32 * 8 * 128 * 2 * 4096
    assert kv_cache_bytes(32, 8, 128, 4096, "fp16") == expected


def test_linear_in_tokens():
    a = kv_cache_bytes(12, 4, 64, 1000, "fp16")
    b = kv_cache_bytes(12, 4, 64, 2000, "fp16")
    assert b == 2 * a


def test_dtype_halves():
    f32 = kv_cache_bytes(10, 4, 64, 512, "fp32")
    f16 = kv_cache_bytes(10, 4, 64, 512, "fp16")
    assert f32 == 2 * f16
    assert kv_cache_bytes(10, 4, 64, 512, "q8_0") == f16 // 2


def test_gqa_is_smaller_than_mha():
    mha = kv_cache_bytes(32, 32, 128, 4096, "fp16")
    gqa = kv_cache_bytes(32, 8, 128, 4096, "fp16")
    assert gqa == mha // 4


def test_sliding_window_caps_growth():
    full = kv_cache_bytes(10, 4, 64, 8192, "fp16")
    windowed = kv_cache_bytes(10, 4, 64, 8192, "fp16", window=4096)
    assert windowed == full // 2


def test_gguf_estimate_is_consistent(tiny_gguf):
    card, _ = read_gguf(tiny_gguf)
    rep = estimate_gguf(card, seq_len=512)
    assert rep.kv_bytes_per_token == 2 * card.n_layers * card.n_kv_heads * card.head_dim * 2
    assert rep.kv_bytes == rep.kv_bytes_per_token * 512
    assert rep.weights_bytes == card.tensor_bytes
    assert len(rep.per_layer_kv) == card.n_layers
    assert sum(l["bytes"] for l in rep.per_layer_kv) == rep.kv_bytes


def test_pools_sum_to_total(tiny_gguf):
    card, _ = read_gguf(tiny_gguf)
    rep = estimate_gguf(card, seq_len=256)
    assert sum(p.bytes for p in rep.pools()) == rep.total_bytes
    assert abs(sum(p.pct for p in rep.pools()) - 100.0) < 0.01


def test_gqa_note_is_present(tiny_gguf):
    card, _ = read_gguf(tiny_gguf)
    rep = estimate_gguf(card, seq_len=128)
    assert any("Grouped-query" in n for n in rep.notes)


def test_human_readable():
    assert human(0) == "0 B"
    assert human(1536) == "1.50 KB"
    assert human(2 * 1024**3).endswith("GB")
