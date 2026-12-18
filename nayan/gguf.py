"""nayan.gguf -- a dependency-free reader for GGUF model files.

GGUF is the container format used by llama.cpp, Ollama, LM Studio and most
quantised releases on the Hugging Face Hub. Reading the container directly gives
nayan three things no inference API will ever tell you:

* the exact tensor table      -> how many bytes every weight really occupies
* the architecture hyper-params -> the exact KV-cache size, per layer, per token
* the embedded vocabulary     -> the exact token ids a model sees, offline

Nothing here needs torch, numpy, or a running server.
"""

from __future__ import annotations

import json
import math
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Iterator

GGUF_MAGIC = b"GGUF"

# ---------------------------------------------------------------------------
# GGUF value types
# ---------------------------------------------------------------------------
T_UINT8, T_INT8, T_UINT16, T_INT16, T_UINT32, T_INT32, T_FLOAT32, T_BOOL = range(8)
T_STRING, T_ARRAY, T_UINT64, T_INT64, T_FLOAT64 = 8, 9, 10, 11, 12

_FMT = {
    T_UINT8: "<B",
    T_INT8: "<b",
    T_UINT16: "<H",
    T_INT16: "<h",
    T_UINT32: "<I",
    T_INT32: "<i",
    T_FLOAT32: "<f",
    T_BOOL: "<B",
    T_UINT64: "<Q",
    T_INT64: "<q",
    T_FLOAT64: "<d",
}

# ---------------------------------------------------------------------------
# ggml tensor types: (block size, bytes per block)
# ---------------------------------------------------------------------------
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
}

# tokenizer.ggml.token_type values
TOK_NORMAL, TOK_UNKNOWN, TOK_CONTROL, TOK_USER_DEFINED, TOK_UNUSED, TOK_BYTE = range(1, 7)


class GGUFError(Exception):
    """Raised when a file is not a readable GGUF container."""


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------
class _Reader:
    """Sequential little-endian reader over an open binary file."""

    __slots__ = ("f", "pos")

    def __init__(self, f: BinaryIO) -> None:
        self.f = f
        self.pos = 0

    def take(self, n: int) -> bytes:
        b = self.f.read(n)
        if len(b) != n:
            raise GGUFError(f"unexpected end of file at offset {self.pos} (wanted {n} bytes)")
        self.pos += n
        return b

    def unpack(self, fmt: str) -> Any:
        n = struct.calcsize(fmt)
        return struct.unpack(fmt, self.take(n))[0]

    def u8(self) -> int:
        return self.unpack("<B")

    def u16(self) -> int:
        return self.unpack("<H")

    def u32(self) -> int:
        return self.unpack("<I")

    def u64(self) -> int:
        return self.unpack("<Q")

    def string(self, len_fmt: str = "<Q") -> str:
        n = self.unpack(len_fmt)
        return self.take(n).decode("utf-8", errors="replace")

    def value(self, vtype: int, len_fmt: str = "<Q") -> Any:
        if vtype == T_STRING:
            return self.string(len_fmt)
        if vtype == T_ARRAY:
            item_type = self.u32()
            count = self.unpack(len_fmt)
            return [self.value(item_type, len_fmt) for _ in range(count)]
        fmt = _FMT.get(vtype)
        if fmt is None:
            raise GGUFError(f"unknown metadata value type {vtype}")
        val = self.unpack(fmt)
        return bool(val) if vtype == T_BOOL else val


# ---------------------------------------------------------------------------
# Tensors
# ---------------------------------------------------------------------------
@dataclass
class TensorInfo:
    name: str
    shape: list[int]
    ggml_type: int
    offset: int

    @property
    def dtype(self) -> str:
        return GGML_TYPES.get(self.ggml_type, (f"type{self.ggml_type}", 1, 0))[0]

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def nbytes(self) -> int:
        _, block, size = GGML_TYPES.get(self.ggml_type, ("?", 1, 0))
        if block == 0:
            return 0
        return self.n_elements // block * size

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "shape": self.shape,
            "dtype": self.dtype,
            "elements": self.n_elements,
            "bytes": self.nbytes,
        }


def _role_of(name: str) -> str:
    """Classify a tensor by the part of the network it belongs to."""
    n = name
    if "token_embd" in n or "wte" in n:
        return "embedding"
    if "output_norm" in n or n.endswith(".norm.weight") or "ln_f" in n:
        return "final_norm"
    # "blk.0.attn_output.weight" also contains "output.weight", so attention
    # output has to be recognised first.
    if "attn_output" in n or ".o_proj" in n:
        return "attn.out"
    if n == "output.weight" or n.startswith("output.") or "lm_head" in n:
        return "lm_head"
    if "attn_q" in n or ".q_proj" in n:
        return "attn.q"
    if "attn_k" in n or ".k_proj" in n:
        return "attn.k"
    if "attn_v" in n or ".v_proj" in n:
        return "attn.v"
    if "attn_norm" in n:
        return "attn.norm"
    if "ffn_gate" in n or "gate_proj" in n:
        return "mlp.gate"
    if "ffn_up" in n or "up_proj" in n:
        return "mlp.up"
    if "ffn_down" in n or "down_proj" in n:
        return "mlp.down"
    if "ffn_norm" in n:
        return "mlp.norm"
    if "attn_q_norm" in n:
        return "attn.q_norm"
    if "attn_k_norm" in n:
        return "attn.k_norm"
    if "rope" in n:
        return "rope"
    return "other"


@dataclass
class ModelCard:
    """Everything nayan knows about a model file, without running it."""

    path: str = ""
    name: str = ""
    architecture: str = ""
    n_layers: int = 0
    hidden_size: int = 0
    n_heads: int = 0
    n_kv_heads: int = 0
    head_dim: int = 0
    ffn_size: int = 0
    vocab_size: int = 0
    context_length: int = 0
    rope_dim: int = 0
    rms_eps: float | None = None
    file_bytes: int = 0
    tensor_bytes: int = 0
    data_start: int = 0  # absolute offset where tensor data begins
    quant_mix: dict[str, int] = field(default_factory=dict)
    tensors: list[TensorInfo] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    tokenizer_model: str = ""
    n_tokens: int = 0
    has_chat_template: bool = False
    source: str = "gguf"

    # ---- derived -----------------------------------------------------------
    @property
    def params(self) -> int:
        return sum(t.n_elements for t in self.tensors)

    @property
    def bits_per_weight(self) -> float:
        p = self.params
        return (self.tensor_bytes * 8 / p) if p else 0.0

    def tensors_by_role(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for t in self.tensors:
            role = _role_of(t.name)
            slot = out.setdefault(role, {"count": 0, "bytes": 0, "elements": 0})
            slot["count"] += 1
            slot["bytes"] += t.nbytes
            slot["elements"] += t.n_elements
        return out

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "name": self.name,
            "architecture": self.architecture,
            "n_layers": self.n_layers,
            "hidden_size": self.hidden_size,
            "n_heads": self.n_heads,
            "n_kv_heads": self.n_kv_heads,
            "head_dim": self.head_dim,
            "ffn_size": self.ffn_size,
            "vocab_size": self.vocab_size,
            "context_length": self.context_length,
            "rope_dim": self.rope_dim,
            "rms_eps": self.rms_eps,
            "file_bytes": self.file_bytes,
            "tensor_bytes": self.tensor_bytes,
            "params": self.params,
            "bits_per_weight": round(self.bits_per_weight, 3),
            "quant_mix": self.quant_mix,
            "tokenizer_model": self.tokenizer_model,
            "n_tokens": self.n_tokens,
            "has_chat_template": self.has_chat_template,
            "source": self.source,
            "tensors_by_role": self.tensors_by_role(),
            "n_tensors": len(self.tensors),
        }


# ---------------------------------------------------------------------------
# Tokenizer: rebuild the exact tokenizer the model was trained with
# ---------------------------------------------------------------------------
def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2's reversible byte -> printable-unicode map (byte-level BPE)."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


_BYTE_ENCODER = _bytes_to_unicode()
_BYTE_DECODER = {v: k for k, v in _BYTE_ENCODER.items()}

# Pre-tokenisation patterns, keyed by tokenizer.ggml.pre
_PRE_PATTERNS: dict[str, str] = {
    "llama-bpe": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    "llama3": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    "qwen2": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    "deepseek": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    "gpt2": r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+",
    "default": r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+",
}

# Architecture -> (tokenizer family, pre pattern)
_ARCH_TOKENIZER = {
    "llama": ("spm", "default"),
    "baichuan": ("spm", "default"),
    "qwen2": ("bpe", "qwen2"),
    "qwen3": ("bpe", "qwen2"),
    "qwen2moe": ("bpe", "qwen2"),
    "qwen2vl": ("bpe", "qwen2"),
    "llama4": ("bpe", "llama-bpe"),
    "gemma": ("spm", "default"),
    "gemma2": ("spm", "default"),
    "gemma3": ("spm", "default"),
    "phi2": ("spm", "default"),
    "phi3": ("bpe", "llama-bpe"),
    "falcon": ("bpe", "gpt2"),
    "gpt2": ("bpe", "gpt2"),
    "gptneox": ("bpe", "gpt2"),
    "starcoder": ("bpe", "gpt2"),
    "deepseek2": ("bpe", "deepseek"),
    "deepseek": ("bpe", "deepseek"),
    "mistral": ("spm", "default"),
    "internlm2": ("bpe", "llama-bpe"),
    "command-r": ("bpe", "llama-bpe"),
    "olmo": ("bpe", "gpt2"),
    "smollm": ("bpe", "llama-bpe"),
}


class GGUFTokenizer:
    """Exact tokenizer reconstructed from the GGUF vocabulary.

    Supports the two families llama.cpp ships: score-merge SentencePiece
    (``tokenizer.ggml.model == "llama"``) and byte-level BPE with merge ranks
    (``"gpt2"``, used by llama-3, qwen2/3, deepseek, ...).
    """

    def __init__(
        self,
        tokens: list[str],
        scores: list[float] | None = None,
        token_types: list[int] | None = None,
        merges: list[str] | None = None,
        model: str = "llama",
        pre: str | None = None,
        special_ids: dict[str, int] | None = None,
        add_space_prefix: bool = True,
    ) -> None:
        self.tokens = tokens
        self.scores = scores or [0.0] * len(tokens)
        self.token_types = token_types or [TOK_NORMAL] * len(tokens)
        self.merges = merges or []
        self.model = model
        self.pre = pre or "default"
        self.special_ids = special_ids or {}
        self.add_space_prefix = add_space_prefix

        self.vocab: dict[str, int] = {t: i for i, t in enumerate(tokens)}
        self.merge_ranks: dict[tuple[str, str], int] = {}
        for rank, m in enumerate(self.merges):
            parts = m.split(" ")
            if len(parts) == 2:
                self.merge_ranks[(parts[0], parts[1])] = rank

        self.byte_tokens: dict[int, int] = {}
        for i, t in enumerate(tokens):
            if len(t) == 6 and t.startswith("<0x") and t.endswith(">"):
                try:
                    self.byte_tokens[int(t[3:5], 16)] = i
                except ValueError:
                    pass

        # special / control tokens, longest first so prefixes don't shadow
        self._special = sorted(
            (
                (t, i)
                for i, t in enumerate(tokens)
                if self.token_types[i] in (TOK_CONTROL, TOK_USER_DEFINED) and len(t) > 2
            ),
            key=lambda p: -len(p[0]),
        )
        self._pre_re = self._compile_pre()

    # -- construction --------------------------------------------------------
    @classmethod
    def from_metadata(cls, md: dict[str, Any], architecture: str = "") -> "GGUFTokenizer":
        tokens = md.get("tokenizer.ggml.tokens")
        if not tokens:
            raise GGUFError("GGUF file carries no tokenizer vocabulary")
        merges = md.get("tokenizer.ggml.merges")
        if merges and isinstance(merges[0], str) and "\u0120" in merges[0]:
            pass
        model = md.get("tokenizer.ggml.model", "llama")
        pre = md.get("tokenizer.ggml.pre")
        arch = architecture or str(md.get("general.architecture", ""))
        if pre is None:
            family, pre = _ARCH_TOKENIZER.get(arch, ("bpe" if merges else "spm", "default"))
        special = {}
        add_space = md.get("tokenizer.ggml.add_space_prefix")
        for key, name in (
            ("tokenizer.ggml.bos_token_id", "bos"),
            ("tokenizer.ggml.eos_token_id", "eos"),
            ("tokenizer.ggml.unknown_token_id", "unk"),
            ("tokenizer.ggml.padding_token_id", "pad"),
        ):
            if key in md:
                special[name] = md[key]
        return cls(
            tokens=tokens,
            scores=md.get("tokenizer.ggml.scores"),
            token_types=md.get("tokenizer.ggml.token_type"),
            merges=merges,
            model=model,
            pre=pre,
            special_ids=special,
            add_space_prefix=bool(add_space) if add_space is not None else True,
        )

    def _compile_pre(self):
        pat = _PRE_PATTERNS.get(self.pre, _PRE_PATTERNS["default"])
        try:
            import regex as _re  # supports \p{L}

            return _re.compile(pat)
        except Exception:  # pragma: no cover - fallback when `regex` is absent
            return re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")

    # -- properties ----------------------------------------------------------
    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    @property
    def family(self) -> str:
        return (
            "byte-level BPE"
            if self.model == "gpt2" or self.merges
            else "SentencePiece (score merge)"
        )

    def is_special(self, token_id: int) -> bool:
        t = self.token_types[token_id] if token_id < len(self.token_types) else TOK_NORMAL
        return t in (TOK_CONTROL, TOK_USER_DEFINED)

    # -- encoding ------------------------------------------------------------
    def encode(self, text: str, add_bos: bool = False) -> list[int]:
        if not text:
            return [self.special_ids["bos"]] if add_bos and "bos" in self.special_ids else []
        ids: list[int] = []
        if add_bos and "bos" in self.special_ids:
            ids.append(self.special_ids["bos"])
        for chunk, special_id in self._split_specials(text):
            if special_id is not None:
                ids.append(special_id)
            elif chunk:
                ids.extend(self._encode_plain(chunk))
        return ids

    def _split_specials(self, text: str) -> Iterator[tuple[str, int | None]]:
        if not self._special:
            yield text, None
            return
        buf, i = "", 0
        while i < len(text):
            for tok, tid in self._special:
                if text.startswith(tok, i):
                    if buf:
                        yield buf, None
                        buf = ""
                    yield tok, tid
                    i += len(tok)
                    break
            else:
                buf += text[i]
                i += 1
        if buf:
            yield buf, None

    def _encode_plain(self, text: str) -> list[int]:
        if self.model == "gpt2" or self.merges:
            return self._encode_bpe(text)
        return self._encode_spm(text)

    def _encode_bpe(self, text: str) -> list[int]:
        out: list[int] = []
        for piece in self._pre_re.findall(text):
            mapped = "".join(_BYTE_ENCODER[b] for b in piece.encode("utf-8"))
            out.extend(self._bpe_merge(mapped))
        return out

    def _bpe_merge(self, word: str) -> list[int]:
        if not word:
            return []
        if word in self.vocab:
            return [self.vocab[word]]
        syms = list(word)
        while len(syms) > 1:
            best_rank, best_i = None, None
            for i in range(len(syms) - 1):
                rank = self.merge_ranks.get((syms[i], syms[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank, best_i = rank, i
            if best_i is None:
                break
            syms[best_i : best_i + 2] = [syms[best_i] + syms[best_i + 1]]
        ids: list[int] = []
        for s in syms:
            tid = self.vocab.get(s)
            if tid is not None:
                ids.append(tid)
            else:  # byte fallback
                for b in s.encode("utf-8"):
                    mapped = _BYTE_ENCODER[b]
                    tid = self.vocab.get(mapped) or self.byte_tokens.get(b)
                    if tid is not None:
                        ids.append(tid)
        return ids

    def _encode_spm(self, text: str) -> list[int]:
        norm = text.replace(" ", "\u2581")
        if self.add_space_prefix and norm and not norm.startswith("\u2581"):
            norm = "\u2581" + norm
        syms = list(norm)
        scores = []
        min_score = min(self.scores) if self.scores else 0.0
        for s in syms:
            tid = self.vocab.get(s)
            scores.append(self.scores[tid] if tid is not None else min_score - 10.0)
        while len(syms) > 1:
            best_score, best_i = -math.inf, None
            for i in range(len(syms) - 1):
                merged = syms[i] + syms[i + 1]
                tid = self.vocab.get(merged)
                if tid is None:
                    continue
                sc = self.scores[tid]
                if sc > best_score:
                    best_score, best_i = sc, i
            if best_i is None:
                break
            syms[best_i : best_i + 2] = [syms[best_i] + syms[best_i + 1]]
            scores[best_i : best_i + 2] = [best_score]
        ids: list[int] = []
        for s in syms:
            tid = self.vocab.get(s)
            if tid is not None:
                ids.append(tid)
                continue
            for b in s.encode("utf-8"):
                fallback = self.byte_tokens.get(b)
                if fallback is not None:
                    ids.append(fallback)
                else:
                    unk = self.special_ids.get("unk", 0)
                    ids.append(unk)
        return ids

    # -- decoding ------------------------------------------------------------
    def token_bytes(self, token_id: int) -> bytes:
        if token_id >= len(self.tokens):
            return b""
        t = self.tokens[token_id]
        ttype = self.token_types[token_id] if token_id < len(self.token_types) else TOK_NORMAL
        if ttype == TOK_BYTE and t.startswith("<0x"):
            try:
                return bytes([int(t[3:5], 16)])
            except ValueError:
                return t.encode("utf-8")
        if self.model == "gpt2" or self.merges:
            return bytes(_BYTE_DECODER.get(ch, 0) for ch in t if ch in _BYTE_DECODER) or t.encode(
                "utf-8"
            )
        return t.replace("\u2581", " ").encode("utf-8")

    def decode(self, ids: list[int]) -> str:
        raw = b"".join(self.token_bytes(i) for i in ids)
        return raw.decode("utf-8", errors="replace")

    # -- explanation ---------------------------------------------------------
    def explain(self, text: str, add_bos: bool = False) -> list[dict]:
        """Tokenise and return one record per token, with the raw bytes it carries."""
        out: list[dict] = []
        offset = 0
        for tid in self.encode(text, add_bos=add_bos):
            raw = self.token_bytes(tid)
            piece = self.tokens[tid] if tid < len(self.tokens) else ""
            out.append(
                {
                    "id": tid,
                    "piece": piece,
                    "text": raw.decode("utf-8", errors="replace"),
                    "bytes": list(raw),
                    "hex": raw.hex(),
                    "n_bytes": len(raw),
                    "type": _tok_type_name(
                        self.token_types[tid] if tid < len(self.token_types) else TOK_NORMAL
                    ),
                    "special": self.is_special(tid),
                    "offset": offset,
                }
            )
            offset += len(raw)
        return out


def _tok_type_name(t: int) -> str:
    return {
        TOK_NORMAL: "normal",
        TOK_UNKNOWN: "unknown",
        TOK_CONTROL: "control",
        TOK_USER_DEFINED: "user-defined",
        TOK_UNUSED: "unused",
        TOK_BYTE: "byte",
    }.get(t, "normal")


# ---------------------------------------------------------------------------
# File reader
# ---------------------------------------------------------------------------
def _expand(path: str | Path) -> Path:
    """Let people write gguf:~/models/x.gguf and gguf:$HOME/models/x.gguf."""
    import os

    return Path(os.path.expandvars(os.path.expanduser(str(path))))


def is_gguf(path: str | Path) -> bool:
    try:
        with open(_expand(path), "rb") as f:
            return f.read(4) == GGUF_MAGIC
    except OSError:
        return False


def read_gguf(
    path: str | Path, with_tokenizer: bool = False
) -> tuple[ModelCard, GGUFTokenizer | None]:
    """Parse a GGUF file's header, metadata and tensor table.

    Only the header is read from disk -- a 40 GB model costs the same as a
    40 MB one.
    """
    path = _expand(path)
    with open(path, "rb") as f:
        if f.read(4) != GGUF_MAGIC:
            raise GGUFError(f"{path} is not a GGUF file")
        r = _Reader(f)
        r.pos = 4
        version = r.u32()
        if version not in (1, 2, 3):
            raise GGUFError(f"unsupported GGUF version {version}")
        len_fmt = "<I" if version == 1 else "<Q"
        n_tensors = r.unpack(len_fmt)
        n_kv = r.unpack(len_fmt)

        md: dict[str, Any] = {}
        for _ in range(n_kv):
            key = r.string(len_fmt)
            vtype = r.u32()
            md[key] = r.value(vtype, len_fmt)

        tensors: list[TensorInfo] = []
        for _ in range(n_tensors):
            name = r.string(len_fmt)
            n_dims = r.u32()
            shape = [r.unpack(len_fmt) for _ in range(n_dims)]
            ggml_type = r.u32()
            offset = r.u64()
            tensors.append(TensorInfo(name=name, shape=shape, ggml_type=ggml_type, offset=offset))

    alignment = int(md.get("general.alignment") or 32)
    data_start = (r.pos + alignment - 1) // alignment * alignment

    arch = str(md.get("general.architecture", "")) or _guess_arch(md)
    card = ModelCard(
        path=str(path),
        name=str(md.get("general.name", path.stem)),
        architecture=arch,
        metadata=md,
        tensors=tensors,
        file_bytes=path.stat().st_size,
        tensor_bytes=sum(t.nbytes for t in tensors),
        data_start=data_start,
        source="gguf",
    )

    def m(key: str, default: int = 0) -> int:
        return int(md.get(f"{arch}.{key}", default) or default)

    card.n_layers = m("block_count")
    card.hidden_size = m("embedding_length")
    card.n_heads = m("attention.head_count")
    card.n_kv_heads = m("attention.head_count_kv", card.n_heads) or card.n_heads
    card.head_dim = m("attention.key_length") or (
        card.hidden_size // card.n_heads if card.n_heads else 0
    )
    card.ffn_size = m("feed_forward_length")
    card.context_length = m("context_length")
    card.rope_dim = m("rope.dimension_count")
    card.vocab_size = len(md.get("tokenizer.ggml.tokens", []) or [])
    eps = md.get(f"{arch}.attention.layer_norm_rms_epsilon")
    card.rms_eps = float(eps) if isinstance(eps, (int, float)) else None
    card.tokenizer_model = str(md.get("tokenizer.ggml.model", ""))
    card.n_tokens = card.vocab_size
    card.has_chat_template = "tokenizer.chat_template" in md

    mix: dict[str, int] = {}
    for t in tensors:
        mix[t.dtype] = mix.get(t.dtype, 0) + t.nbytes
    card.quant_mix = dict(sorted(mix.items(), key=lambda kv: -kv[1]))

    tok = None
    if with_tokenizer:
        try:
            tok = GGUFTokenizer.from_metadata(md, arch)
        except GGUFError:
            tok = None
    return card, tok


def _guess_arch(md: dict[str, Any]) -> str:
    for key in md:
        if key.endswith(".block_count"):
            return key[: -len(".block_count")]
    return "unknown"


def read_tokenizer(path: str | Path) -> GGUFTokenizer:
    _, tok = read_gguf(path, with_tokenizer=True)
    if tok is None:
        raise GGUFError(f"{path} has no usable tokenizer")
    return tok


def dump_card_json(card: ModelCard) -> str:
    return json.dumps(card.to_dict(), indent=2)
