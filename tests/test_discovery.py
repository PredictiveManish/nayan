"""Finding models in the four layouts people actually have on disk."""

import json
import shutil
import struct

import pytest

from nayan.discovery import (
    ollama_blob_for,
    safetensors_summary,
    scan_gguf_files,
    scan_hf_cache,
    scan_ollama_store,
)


def _fake_ollama_store(root, name="tinymodel", tag="latest", blob_source=None):
    manifest_dir = root / "manifests" / "registry.ollama.ai" / "library" / name
    manifest_dir.mkdir(parents=True)
    blob_dir = root / "blobs"
    blob_dir.mkdir(parents=True)
    digest = "sha256-" + "a" * 64
    if blob_source:
        shutil.copy(blob_source, blob_dir / digest)
    manifest = {
        "schemaVersion": 2,
        "layers": [
            {
                "mediaType": "application/vnd.ollama.image.license",
                "digest": "sha256-" + "b" * 64,
                "size": 10,
            },
            {
                "mediaType": "application/vnd.ollama.image.model",
                "digest": digest,
                "size": (blob_dir / digest).stat().st_size
                if (blob_dir / digest).is_file()
                else 1000,
            },
        ],
    }
    (manifest_dir / tag).write_text(json.dumps(manifest), encoding="utf-8")
    return digest


def test_finds_ollama_model_and_reads_architecture(tmp_path, tiny_gguf):
    root = tmp_path / "ollama"
    _fake_ollama_store(root, blob_source=tiny_gguf)
    models = scan_ollama_store(root)
    assert len(models) == 1
    m = models[0]
    assert m.name == "tinymodel:latest"
    assert m.architecture == "llama"
    assert m.n_layers == 5
    assert m.n_kv_heads == 4
    assert "ollama" in m.backends
    assert m.tokenizer_available is True


def test_blob_lookup(tmp_path, tiny_gguf):
    root = tmp_path / "ollama"
    _fake_ollama_store(root, blob_source=tiny_gguf)
    blob = ollama_blob_for("tinymodel", root)
    assert blob is not None and blob.is_file()


def test_missing_blob_is_reported_not_crashed(tmp_path):
    root = tmp_path / "ollama"
    _fake_ollama_store(root, blob_source=None)
    models = scan_ollama_store(root)
    assert len(models) == 1
    assert "blob missing" in models[0].extra.get("note", "")


def _write_safetensors(path, tensors):
    """Write a minimal valid safetensors file (header only, no real data)."""
    header = {}
    offset = 0
    payload = b""
    for name, (shape, dtype) in tensors.items():
        count = 1
        for d in shape:
            count *= d
        nbytes = count * {"F32": 4, "BF16": 2, "F16": 2}[dtype]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
        payload += b"\0" * nbytes
    blob = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + payload)


def test_finds_huggingface_cache(tmp_path):
    repo = tmp_path / "models--org--tiny"
    snap = repo / "snapshots" / "rev1"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "num_hidden_layers": 12,
                "hidden_size": 384,
                "num_attention_heads": 6,
                "num_key_value_heads": 2,
                "vocab_size": 32000,
                "max_position_embeddings": 2048,
                "torch_dtype": "bfloat16",
            }
        ),
        encoding="utf-8",
    )
    (snap / "tokenizer.json").write_text("{}", encoding="utf-8")
    _write_safetensors(
        snap / "model.safetensors",
        {
            "model.embed_tokens.weight": ([32000, 384], "BF16"),
            "model.layers.0.self_attn.q_proj.weight": ([384, 384], "BF16"),
        },
    )
    models = scan_hf_cache(tmp_path)
    assert len(models) == 1
    m = models[0]
    assert m.name == "org/tiny"
    assert m.n_layers == 12
    assert m.n_kv_heads == 2
    assert m.deep is True
    assert m.params == 32000 * 384 + 384 * 384
    assert m.size_bytes == m.params * 2


def test_safetensors_summary_ignores_metadata(tmp_path):
    p = tmp_path / "x.safetensors"
    _write_safetensors(p, {"w": ([4, 8], "F32")})
    params, nbytes = safetensors_summary(p)
    assert params == 32
    assert nbytes == 128


def test_gguf_scan_finds_files(tmp_path, tiny_gguf):
    shutil.copy(tiny_gguf, tmp_path / "model.gguf")
    (tmp_path / "notes.txt").write_text("not a model", encoding="utf-8")
    models = scan_gguf_files([str(tmp_path)])
    assert len(models) == 1
    assert models[0].fmt == "gguf"
    assert models[0].n_layers == 5


def test_broken_store_never_raises(tmp_path):
    (tmp_path / "manifests" / "x").mkdir(parents=True)
    (tmp_path / "manifests" / "x" / "junk").write_text("{not json", encoding="utf-8")
    assert scan_ollama_store(tmp_path) == []
