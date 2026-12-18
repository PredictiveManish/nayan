"""nayan.weights -- open the numbers themselves.

Everything else in nayan watches a model *run*. This module opens the file
and reads what it is made of: the actual numbers in the actual tables, decoded
out of whatever quantisation the file uses, to the same arithmetic llama.cpp
uses.

A GGUF is a header, then a table of tables, then the tables themselves. Almost
every table is quantised: 32 or 256 numbers share one or two 16-bit scale
factors, and each number is stored as a 4- or 6-bit code. Reading one number
means finding its block, unpacking the code, and multiplying by the scale --
which is exactly what the model does at run time, on every weight, for every
token.

Two things make this useful rather than a curiosity:

* you can see the **codes** the file really stores, not just the floats they
  decode to -- that is where the lossy part of a 4-bit model lives;
* a window is decoded on demand from a memory map, so looking at 12 columns of
  a 151,936-column table costs 12 columns, not 600 MB.

Decoders are cross-checked against ``gguf.quants.dequantize`` in the test suite
for every type this module claims to support.
"""

from __future__ import annotations

import math
import mmap
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from .gguf import GGML_TYPES, ModelCard, TensorInfo, read_gguf

# Types this module can turn into numbers. Everything else reports a notice
# instead of inventing values.
DECODABLE = {
    "F32",
    "F16",
    "BF16",
    "Q4_0",
    "Q4_1",
    "Q5_0",
    "Q5_1",
    "Q8_0",
    "Q2_K",
    "Q3_K",
    "Q4_K",
    "Q5_K",
    "Q6_K",
}

# Types whose codes are meaningful to display (the quantised ones).
CODED = {"Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"}

_F16 = struct.Struct("<e")
_F32 = struct.Struct("<f")


def _f32(x: float) -> float:
    """Round a Python double to float32, the way the reference maths does."""
    return _F32.unpack(_F32.pack(x))[0]


# ---------------------------------------------------------------------------
# block decoders: (values, codes) for one block of `bs` weights
# ---------------------------------------------------------------------------
def _dec_f32(b: bytes) -> tuple[list[float], None]:
    n = len(b) // 4
    return list(struct.unpack_from(f"<{n}f", b)), None


def _dec_f16(b: bytes) -> tuple[list[float], None]:
    n = len(b) // 2
    return [_F16.unpack_from(b, 2 * i)[0] for i in range(n)], None


def _dec_bf16(b: bytes) -> tuple[list[float], None]:
    n = len(b) // 2
    out = []
    for i in range(n):
        hi = struct.unpack_from("<H", b, 2 * i)[0]
        out.append(struct.unpack("<f", struct.pack("<I", hi << 16))[0])
    return out, None


def _dec_q4_0(b: bytes) -> tuple[list[float], list[int]]:
    d = _F16.unpack_from(b, 0)[0]
    qs = b[2:18]
    codes = [x & 0x0F for x in qs] + [x >> 4 for x in qs]
    return [_f32(d * (q - 8)) for q in codes], codes


def _dec_q4_1(b: bytes) -> tuple[list[float], list[int]]:
    d = _F16.unpack_from(b, 0)[0]
    m = _F16.unpack_from(b, 2)[0]
    qs = b[4:20]
    codes = [x & 0x0F for x in qs] + [x >> 4 for x in qs]
    return [_f32(d * q + m) for q in codes], codes


def _dec_q5_0(b: bytes) -> tuple[list[float], list[int]]:
    d = _F16.unpack_from(b, 0)[0]
    qh = struct.unpack_from("<I", b, 2)[0]
    qs = b[6:22]
    codes = [((qs[j] & 0x0F) | (((qh >> j) & 1) << 4)) for j in range(16)]
    codes += [((qs[j] >> 4) | (((qh >> (j + 16)) & 1) << 4)) for j in range(16)]
    return [_f32(d * (q - 16)) for q in codes], codes


def _dec_q5_1(b: bytes) -> tuple[list[float], list[int]]:
    d = _F16.unpack_from(b, 0)[0]
    m = _F16.unpack_from(b, 2)[0]
    qh = struct.unpack_from("<I", b, 4)[0]
    qs = b[8:24]
    codes = [((qs[j] & 0x0F) | (((qh >> j) & 1) << 4)) for j in range(16)]
    codes += [((qs[j] >> 4) | (((qh >> (j + 16)) & 1) << 4)) for j in range(16)]
    return [_f32(d * q + m) for q in codes], codes


def _dec_q8_0(b: bytes) -> tuple[list[float], list[int]]:
    d = _F16.unpack_from(b, 0)[0]
    codes = list(struct.unpack_from("<32b", b, 2))
    return [_f32(d * q) for q in codes], codes


def _get_scale_min_k4(j: int, q: bytes) -> tuple[int, int]:
    """llama.cpp's packed 6-bit scale/min unpacking for Q4_K / Q5_K."""
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    return ((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))


def _dec_q2_k(b: bytes) -> tuple[list[float], list[int]]:
    # block_q2_k is scales[16], qs[64], d, dmin -- scales come first.
    scales = b[0:16]
    qs = b[16:80]
    d = _F16.unpack_from(b, 80)[0]
    dmin = _F16.unpack_from(b, 82)[0]
    values: list[float] = []
    codes: list[int] = []
    q = 0
    is_ = 0
    for _n in range(0, 256, 128):
        shift = 0
        for _j in range(4):
            sc = scales[is_]
            is_ += 1
            dl, ml = _f32(d * (sc & 0x0F)), _f32(dmin * (sc >> 4))
            for l in range(16):
                c = (qs[q + l] >> shift) & 3
                codes.append(c)
                values.append(_f32(dl * c - ml))
            sc = scales[is_]
            is_ += 1
            dl, ml = _f32(d * (sc & 0x0F)), _f32(dmin * (sc >> 4))
            for l in range(16):
                c = (qs[q + 16 + l] >> shift) & 3
                codes.append(c)
                values.append(_f32(dl * c - ml))
            shift += 2
        q += 32
    return values, codes


def _dec_q3_k(b: bytes) -> tuple[list[float], list[int]]:
    hmask = b[0:32]
    qs = b[32:96]
    raw = b[96:108]
    d_all = _F16.unpack_from(b, 108)[0]

    kmask1, kmask2 = 0x03030303, 0x0F0F0F0F
    aux = list(struct.unpack_from("<3I", raw)) + [0]
    tmp = aux[2]
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4)
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4)
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4)
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4)
    scales = struct.unpack("<16b", struct.pack("<4I", *aux))

    values: list[float] = []
    codes: list[int] = []
    q, is_, m = 0, 0, 1
    for _n in range(0, 256, 128):
        shift = 0
        for _j in range(4):
            dl = _f32(d_all * (scales[is_] - 32))
            is_ += 1
            for l in range(16):
                c = (qs[q + l] >> shift) & 3
                # hmask is 32 shared bytes: one bit per weight, selected by m,
                # and it never advances with q -- only m shifts.
                hi = 0 if (hmask[l] & m) else 4
                codes.append(c)
                values.append(_f32(dl * (c - hi)))
            dl = _f32(d_all * (scales[is_] - 32))
            is_ += 1
            for l in range(16):
                c = (qs[q + 16 + l] >> shift) & 3
                hi = 0 if (hmask[l + 16] & m) else 4
                codes.append(c)
                values.append(_f32(dl * (c - hi)))
            shift += 2
            m = (m << 1) & 0xFF
        q += 32
    return values, codes


def _dec_q4_k(b: bytes) -> tuple[list[float], list[int]]:
    d = _F16.unpack_from(b, 0)[0]
    dmin = _F16.unpack_from(b, 2)[0]
    scales = b[4:16]
    qs = b[16:144]
    values: list[float] = []
    codes: list[int] = []
    is_, q = 0, 0
    for _j in range(0, 256, 64):
        sc, m = _get_scale_min_k4(is_ + 0, scales)
        d1, m1 = _f32(d * sc), _f32(dmin * m)
        sc, m = _get_scale_min_k4(is_ + 1, scales)
        d2, m2 = _f32(d * sc), _f32(dmin * m)
        for l in range(32):
            c = qs[q + l] & 0x0F
            codes.append(c)
            values.append(_f32(_f32(d1 * c) - m1))
        for l in range(32):
            c = qs[q + l] >> 4
            codes.append(c)
            values.append(_f32(_f32(d2 * c) - m2))
        q += 32
        is_ += 2
    return values, codes


def _dec_q5_k(b: bytes) -> tuple[list[float], list[int]]:
    d = _F16.unpack_from(b, 0)[0]
    dmin = _F16.unpack_from(b, 2)[0]
    scales = b[4:16]
    qh = b[16:48]
    qs = b[48:176]
    values: list[float] = []
    codes: list[int] = []
    u1, u2, is_, q = 1, 2, 0, 0
    for _j in range(0, 256, 64):
        sc, m = _get_scale_min_k4(is_ + 0, scales)
        d1, m1 = _f32(d * sc), _f32(dmin * m)
        sc, m = _get_scale_min_k4(is_ + 1, scales)
        d2, m2 = _f32(d * sc), _f32(dmin * m)
        for l in range(32):
            c = (qs[q + l] & 0x0F) + (16 if (qh[l] & u1) else 0)
            codes.append(c)
            values.append(_f32(_f32(d1 * c) - m1))
        for l in range(32):
            c = (qs[q + l] >> 4) + (16 if (qh[l] & u2) else 0)
            codes.append(c)
            values.append(_f32(_f32(d2 * c) - m2))
        q += 32
        is_ += 2
        u1 <<= 2
        u2 <<= 2
    return values, codes


def _dec_q6_k(b: bytes) -> tuple[list[float], list[int]]:
    ql = b[0:128]
    qh = b[128:192]
    scales = struct.unpack("<16b", b[192:208])
    d = _F16.unpack_from(b, 208)[0]
    values: list[float] = []
    codes: list[int] = []
    qo, ho, so = 0, 0, 0
    for _n in range(0, 256, 128):
        for l in range(32):
            is_ = l // 16
            c1 = ((ql[qo + l] & 0x0F) | (((qh[ho + l] >> 0) & 3) << 4)) - 32
            c2 = ((ql[qo + l + 32] & 0x0F) | (((qh[ho + l] >> 2) & 3) << 4)) - 32
            c3 = ((ql[qo + l] >> 4) | (((qh[ho + l] >> 4) & 3) << 4)) - 32
            c4 = ((ql[qo + l + 32] >> 4) | (((qh[ho + l] >> 6) & 3) << 4)) - 32
            values.append(_f32(_f32(d * scales[so + is_ + 0]) * c1))
            codes.append(c1 + 32)
            values.append(_f32(_f32(d * scales[so + is_ + 2]) * c2))
            codes.append(c2 + 32)
            values.append(_f32(_f32(d * scales[so + is_ + 4]) * c3))
            codes.append(c3 + 32)
            values.append(_f32(_f32(d * scales[so + is_ + 6]) * c4))
            codes.append(c4 + 32)
        qo += 64
        ho += 32
        so += 8
    # the four interleaved runs above produce 128 values in c1,c2,c3,c4 order;
    # put them back into weight order: y[l], y[l+32], y[l+64], y[l+96]
    reordered_v = [0.0] * 256
    reordered_c = [0] * 256
    for n in range(0, 256, 128):
        base = n
        for l in range(32):
            i = (n // 128) * 128 + l * 4
            reordered_v[base + l + 0] = values[i + 0]
            reordered_v[base + l + 32] = values[i + 1]
            reordered_v[base + l + 64] = values[i + 2]
            reordered_v[base + l + 96] = values[i + 3]
            reordered_c[base + l + 0] = codes[i + 0]
            reordered_c[base + l + 32] = codes[i + 1]
            reordered_c[base + l + 64] = codes[i + 2]
            reordered_c[base + l + 96] = codes[i + 3]
    return reordered_v, reordered_c


_DECODERS = {
    "F32": _dec_f32,
    "F16": _dec_f16,
    "BF16": _dec_bf16,
    "Q4_0": _dec_q4_0,
    "Q4_1": _dec_q4_1,
    "Q5_0": _dec_q5_0,
    "Q5_1": _dec_q5_1,
    "Q8_0": _dec_q8_0,
    "Q2_K": _dec_q2_k,
    "Q3_K": _dec_q3_k,
    "Q4_K": _dec_q4_k,
    "Q5_K": _dec_q5_k,
    "Q6_K": _dec_q6_k,
}


# ---------------------------------------------------------------------------
# the file
# ---------------------------------------------------------------------------
@dataclass
class Window:
    """A rectangle of one table, decoded."""

    name: str
    dtype: str
    shape: list[int]
    rows: int
    cols: int
    row_ids: list[int]
    col_ids: list[int]
    values: list[list[float]] | None
    codes: list[list[int]] | None
    code_levels: int
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "dtype": self.dtype,
            "shape": self.shape,
            "total_rows": self.rows,
            "total_cols": self.cols,
            "row_ids": self.row_ids,
            "col_ids": self.col_ids,
            "values": self.values,
            "codes": self.codes,
            "code_levels": self.code_levels,
            "note": self.note,
            "count": self.rows * self.cols,
        }


class WeightsFile:
    """Memory-mapped access to the numbers inside a GGUF file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.card, _ = read_gguf(self.path, with_tokenizer=False)
        self._f = open(self.path, "rb")
        try:
            self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        except Exception:
            self._f.close()
            raise
        self._by_name = {t.name: t for t in self.card.tensors}
        self._data_start = getattr(self.card, "data_start", 0)

    # -- lifecycle ----------------------------------------------------------
    def close(self) -> None:
        try:
            self._mm.close()
        finally:
            self._f.close()

    def __enter__(self) -> "WeightsFile":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- inventory ----------------------------------------------------------
    def tensors(self) -> list[TensorInfo]:
        return list(self.card.tensors)

    def tensor(self, name: str) -> TensorInfo:
        if name not in self._by_name:
            raise KeyError(f"no tensor named {name!r} in {self.path.name}")
        return self._by_name[name]

    def _geometry(self, t: TensorInfo) -> tuple[int, int, int, int]:
        """(row_length, block_size, bytes_per_block, row_stride)"""
        name, block, size = GGML_TYPES.get(t.ggml_type, ("?", 1, 0))
        row_len = t.shape[0] if t.shape else 1
        nblocks = (row_len + block - 1) // block
        return row_len, block, size, nblocks * size

    # -- decoding -----------------------------------------------------------
    def read(
        self,
        name: str,
        row0: int = 0,
        col0: int = 0,
        nrows: int = 8,
        ncols: int = 12,
        tail: bool = False,
    ) -> Window:
        """Decode a window of one table.

        ``tail`` moves the window to the far corner, so the page can show how
        far a 151,936-column table really goes.
        """
        t = self.tensor(name)
        dtype = t.dtype
        if dtype not in DECODABLE:
            return Window(
                name=name,
                dtype=dtype,
                shape=t.shape,
                rows=0,
                cols=0,
                row_ids=[],
                col_ids=[],
                values=None,
                codes=None,
                code_levels=0,
                note=(
                    f"{dtype} blocks are not decoded here; the numbers are packed "
                    "with a scheme nayan does not unpack. The table is "
                    f"{t.nbytes:,} bytes of {dtype}."
                ),
            )

        total_rows = t.shape[1] if len(t.shape) > 1 else 1
        row_len, block, size, stride = self._geometry(t)
        total_cols = row_len

        nrows = max(1, min(int(nrows), total_rows))
        ncols = max(1, min(int(ncols), total_cols))
        r0 = max(0, total_rows - nrows) if tail else max(0, min(int(row0), total_rows - nrows))
        c0 = max(0, total_cols - ncols) if tail else max(0, min(int(col0), total_cols - ncols))

        # only the blocks that cover the requested columns are unpacked
        b0 = c0 // block
        b1 = min((c0 + ncols + block - 1) // block, (row_len + block - 1) // block)
        start_col = b0 * block
        want_cols = b1 * block - start_col

        dec = _DECODERS[dtype]
        values: list[list[float]] = []
        codes: list[list[int]] | None = [] if dtype in CODED else None
        base = self._data_start + t.offset

        for r in range(r0, r0 + nrows):
            row_start = base + r * stride + b0 * size
            vals: list[float] = []
            cds: list[int] = []
            for b in range(b1 - b0):
                blk = self._mm[row_start + b * size : row_start + (b + 1) * size]
                v, c = dec(blk)
                vals.extend(v)
                if c:
                    cds.extend(c)
            lo = c0 - start_col
            values.append([round(v, 6) for v in vals[lo : lo + ncols]])
            if codes is not None:
                codes.append(cds[lo : lo + ncols] if cds else [])

        levels = _code_levels(dtype)
        return Window(
            name=name,
            dtype=dtype,
            shape=t.shape,
            rows=total_rows,
            cols=total_cols,
            row_ids=list(range(r0, r0 + nrows)),
            col_ids=list(range(c0, c0 + ncols)),
            values=values,
            codes=codes,
            code_levels=levels,
        )

    def vector(self, name: str, row: int = 0, limit: int = 0) -> list[float]:
        """One full row, decoded -- an embedding for a token, a norm vector."""
        t = self.tensor(name)
        if t.dtype not in DECODABLE:
            return []
        row_len, block, size, stride = self._geometry(t)
        n = row_len if not limit else min(limit, row_len)
        b1 = (n + block - 1) // block
        dec = _DECODERS[t.dtype]
        base = self._data_start + t.offset + row * stride
        out: list[float] = []
        for b in range(b1):
            v, _ = dec(self._mm[base + b * size : base + (b + 1) * size])
            out.extend(v)
        return out[:n]

    def stats(self, name: str, max_blocks: int = 256) -> dict:
        """Distribution of one table, sampled across its rows."""
        t = self.tensor(name)
        dtype = t.dtype
        if dtype not in DECODABLE:
            return {"name": name, "dtype": dtype, "note": "not decodable"}
        row_len, block, size, stride = self._geometry(t)
        total_rows = t.shape[1] if len(t.shape) > 1 else 1
        per_row = (row_len + block - 1) // block

        rows = max(1, min(total_rows, max(1, max_blocks // max(per_row, 1))))
        step = max(1, total_rows // rows)
        picked = list(range(0, total_rows, step))[:rows]

        dec = _DECODERS[dtype]
        base = self._data_start + t.offset
        vals: list[float] = []
        hist: dict[int, int] = {}
        scales: list[float] = []
        for r in picked:
            row_start = base + r * stride
            for b in range(per_row):
                blk = self._mm[row_start + b * size : row_start + (b + 1) * size]
                v, c = dec(blk)
                vals.extend(v)
                if c:
                    for code in c:
                        hist[code] = hist.get(code, 0) + 1
                if dtype in ("Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0"):
                    scales.append(_F16.unpack_from(blk, 0)[0])
                elif dtype in ("Q4_K", "Q5_K", "Q2_K"):
                    scales.append(_F16.unpack_from(blk, 0)[0])
                elif dtype == "Q6_K":
                    scales.append(_F16.unpack_from(blk, 208)[0])

        if not vals:
            return {"name": name, "dtype": dtype, "note": "empty"}
        absmax = max(abs(v) for v in vals) or 1.0
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        return {
            "name": name,
            "dtype": dtype,
            "shape": t.shape,
            "n_bytes": t.nbytes,
            "n_weights": t.n_elements,
            "sampled": len(vals),
            "blocks_sampled": len(picked) * per_row,
            "min": round(min(vals), 6),
            "max": round(max(vals), 6),
            "mean": round(mean, 6),
            "std": round(math.sqrt(var), 6),
            "absmax": round(absmax, 6),
            "zero_fraction": round(sum(1 for v in vals if v == 0) / len(vals), 4),
            "histogram": dict(sorted(hist.items())),
            "code_levels": _code_levels(dtype),
            "scale_min": round(min(scales), 8) if scales else None,
            "scale_max": round(max(scales), 8) if scales else None,
            "bits_per_weight": round(t.nbytes * 8 / max(t.n_elements, 1), 3),
        }

    # -- the map ------------------------------------------------------------
    def map(self) -> dict:
        """The model as a structure: way in, every block, way out."""
        from .gguf import _role_of

        blocks: dict[int, list[dict]] = {}
        outside: dict[str, list[dict]] = {"in": [], "out": [], "other": []}
        for t in self.card.tensors:
            role = _role_of(t.name)
            entry = {
                "name": t.name,
                "role": role,
                "dtype": t.dtype,
                "shape": t.shape,
                "bytes": t.nbytes,
                "weights": t.n_elements,
                "decodable": t.dtype in DECODABLE,
            }
            idx = _block_index(t.name)
            if idx is not None:
                blocks.setdefault(idx, []).append(entry)
            elif role == "embedding":
                outside["in"].append(entry)
            elif role in ("lm_head", "final_norm"):
                outside["out"].append(entry)
            else:
                outside["other"].append(entry)

        layers = [
            {"layer": i, "tensors": sorted(blocks[i], key=lambda e: _ROLE_ORDER.get(e["role"], 99))}
            for i in sorted(blocks)
        ]
        return {
            "name": self.card.name,
            "architecture": self.card.architecture,
            "n_layers": self.card.n_layers,
            "way_in": outside["in"],
            "layers": layers,
            "way_out": outside["out"],
            "other": outside["other"],
            "totals": {
                "tensor_count": len(self.card.tensors),
                "weights": self.card.params,
                "file_bytes": self.card.file_bytes,
                "tensor_bytes": self.card.tensor_bytes,
                "bits_per_weight": round(self.card.bits_per_weight, 3),
                "decodable_tensors": sum(1 for t in self.card.tensors if t.dtype in DECODABLE),
            },
            "quant_mix": self.card.quant_mix,
        }


# ---------------------------------------------------------------------------
_ROLE_ORDER = {
    "attn.norm": 0,
    "attn.q": 1,
    "attn.k": 2,
    "attn.v": 3,
    "attn.q_norm": 4,
    "attn.k_norm": 5,
    "attn.out": 6,
    "mlp.norm": 7,
    "mlp.gate": 8,
    "mlp.up": 9,
    "mlp.down": 10,
    "other": 20,
}


def _block_index(name: str) -> int | None:
    """``blk.7.attn_q.weight`` -> 7; anything outside a block -> None."""
    parts = name.split(".")
    for i, p in enumerate(parts[:-1]):
        if p == "blk" and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None


def _code_levels(dtype: str) -> int:
    return {
        "Q2_K": 4,
        "Q3_K": 8,
        "Q4_0": 16,
        "Q4_1": 16,
        "Q4_K": 16,
        "Q5_0": 32,
        "Q5_1": 32,
        "Q5_K": 32,
        "Q6_K": 64,
        "Q8_0": 256,
    }.get(dtype, 0)


def describe_tensor(name: str, cols: int) -> str:
    """One plain sentence about what a table is for."""
    n = name.lower()
    if "token_embd" in n or "wte" in n:
        return (
            "The way in: one row per vocabulary entry. The row for a token id is the "
            "vector that token becomes before any layer runs."
        )
    if "output.weight" in n or "lm_head" in n:
        return (
            "The way out: one row per vocabulary entry. The final state is multiplied by "
            "this table to score every possible next token."
        )
    if "attn_q" in n:
        return "Attention query: turns each token's vector into the question it asks of the past."
    if "attn_k" in n:
        return "Attention key: turns each token into the label the future will match against."
    if "attn_v" in n:
        return "Attention value: the content that gets carried forward when a key matches."
    if "attn_output" in n or "o_proj" in n:
        return "Attention output: mixes the per-head results back into one vector."
    if "ffn_gate" in n or "gate_proj" in n:
        return "Feed-forward gate: decides how much of each hidden feature to let through."
    if "ffn_up" in n:
        return "Feed-forward up: expands the vector into a much wider working space."
    if "ffn_down" in n or "down_proj" in n:
        return "Feed-forward down: squeezes the wide working space back to model width."
    if "norm" in n:
        return (
            "A norm table: one number per column, used to rescale the vector. Small, and "
            "not quantised, because rescaling must stay exact."
        )
    if "rope" in n:
        return "Rotary position frequencies."
    return f"A table of {cols:,} numbers per row."
