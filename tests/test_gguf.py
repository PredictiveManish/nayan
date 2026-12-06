"""The GGUF reader and the tokenizer rebuilt from it."""

import json

import pytest

from nayan.gguf import GGUFError, is_gguf, read_gguf, read_tokenizer


def test_header_and_architecture(tiny_gguf):
    card, tok = read_gguf(tiny_gguf, with_tokenizer=True)
    assert card.architecture == "llama"
    assert card.n_layers == 5
    assert card.hidden_size == 64
    assert card.n_heads == 8
    assert card.n_kv_heads == 4          # grouped-query: 8 query heads, 4 kv heads
    assert card.head_dim == 8
    assert card.vocab_size == 512
    assert card.context_length == 2048
    assert tok is not None


def test_tensor_table_adds_up(tiny_gguf):
    card, _ = read_gguf(tiny_gguf)
    total = sum(t.nbytes for t in card.tensors)
    assert total == card.tensor_bytes
    assert 0 < card.tensor_bytes <= card.file_bytes
    assert card.params > 0
    roles = card.tensors_by_role()
    assert roles["attn.q"]["count"] == card.n_layers
    assert roles["attn.k"]["bytes"] == roles["attn.v"]["bytes"]


def test_tensor_shapes_match_config(tiny_gguf):
    card, _ = read_gguf(tiny_gguf)
    q = next(t for t in card.tensors if t.name == "blk.0.attn_q.weight")
    assert q.shape == [card.hidden_size, card.n_heads * card.head_dim]
    k = next(t for t in card.tensors if t.name == "blk.0.attn_k.weight")
    assert k.shape == [card.hidden_size, card.n_kv_heads * card.head_dim]


def test_tokenizer_roundtrip(tiny_tokenizer):
    """SentencePiece prepends a word-boundary space, exactly as llama.cpp does."""
    prefix = " " if tiny_tokenizer.add_space_prefix else ""
    for text in ["Once upon a time", "Hello world", "a", "Tom and Lily went to the park."]:
        ids = tiny_tokenizer.encode(text)
        assert ids, text
        assert tiny_tokenizer.decode(ids) == prefix + text


def test_explain_covers_every_byte(tiny_tokenizer):
    text = "Lily saw a bird."
    recs = tiny_tokenizer.explain(text)
    rebuilt = "".join(r["text"] for r in recs)
    expected = (" " if tiny_tokenizer.add_space_prefix else "") + text
    assert rebuilt == expected
    assert sum(r["n_bytes"] for r in recs) == len(expected.encode())
    assert [r["offset"] for r in recs][0] == 0
    assert all(r["id"] >= 0 for r in recs)


def test_vocab_has_no_duplicates(tiny_tokenizer):
    assert len(tiny_tokenizer.vocab) == len(tiny_tokenizer.tokens)


def test_rejects_non_gguf(tmp_path):
    p = tmp_path / "nope.bin"
    p.write_bytes(b"NOPE" + b"\0" * 64)
    assert is_gguf(p) is False
    with pytest.raises(GGUFError):
        read_gguf(p)


def test_card_serialises(tiny_gguf):
    card, _ = read_gguf(tiny_gguf)
    d = card.to_dict()
    assert json.dumps(d)
    assert d["n_layers"] == 5
    assert d["quant_mix"]


def test_dtype_sizes(tiny_gguf):
    card, _ = read_gguf(tiny_gguf)
    for t in card.tensors:
        if t.dtype == "F32":
            assert t.nbytes == t.n_elements * 4
