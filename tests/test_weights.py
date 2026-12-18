"""Reading the numbers inside a GGUF file.

Two layers of proof:

* a **golden** test against values read from a real file, so the suite runs with
  no extra dependencies;
* a **cross-check** against ``gguf.quants.dequantize`` -- the reference
  implementation -- for every quantisation type nayan claims to decode,
  when that package happens to be installed.
"""

import os
import random
import struct
from pathlib import Path

import pytest

from nayan.weights import WeightsFile, describe_tensor

# The committed fixture is a real 1.1 MB llama file, F32 throughout.
FIXTURE = "tests/fixtures/stories260K.gguf"

# A quantised file is optional: point NAYAN_Q4_FIXTURE at any Q4_0 .gguf to
# run the quantisation-specific golden checks as well.
Q4_FIXTURE = os.environ.get("NAYAN_Q4_FIXTURE", "")


@pytest.fixture(scope="module")
def fixture_path():
    p = Path(FIXTURE)
    if not p.is_file():
        pytest.skip("fixture model missing")
    return str(p)


@pytest.fixture(scope="module")
def q4_path():
    if not Q4_FIXTURE or not Path(Q4_FIXTURE).is_file():
        pytest.skip("set NAYAN_Q4_FIXTURE to a Q4_0 .gguf to run this")
    return Q4_FIXTURE


@pytest.fixture(scope="module")
def q4(q4_path):
    f = WeightsFile(q4_path)
    yield f
    f.close()


@pytest.fixture(scope="module")
def wf(fixture_path):
    f = WeightsFile(fixture_path)
    yield f
    f.close()


# ---------------------------------------------------------------------------
# golden values, read once from the reference implementation
# ---------------------------------------------------------------------------
def test_window_matches_known_values(wf):
    win = wf.read("blk.0.attn_q.weight", nrows=1, ncols=5)
    assert win.dtype == "F32"
    assert win.rows == 64 and win.cols == 64
    assert win.values[0] == pytest.approx(
        [0.044393, 0.079748, -0.008925, 0.019895, 0.026152], abs=1e-6
    )


def test_float_tables_carry_no_codes(wf):
    win = wf.read("blk.0.attn_q.weight", nrows=1, ncols=5)
    assert win.code_levels == 0
    assert win.codes is None


def test_tail_reads_the_far_corner(wf):
    win = wf.read("blk.0.attn_q.weight", nrows=2, ncols=3, tail=True)
    assert win.row_ids == [62, 63]
    assert win.col_ids == [61, 62, 63]
    assert win.values[0] == pytest.approx([0.07511, 0.218797, -0.115684], abs=1e-6)


def test_quantised_window_and_codes(q4):
    win = q4.read("blk.0.attn_q.weight", nrows=1, ncols=5)
    assert win.dtype == "Q4_0"
    assert win.rows == 288 and win.cols == 288
    assert win.values[0] == pytest.approx(
        [0.042236, -0.063354, 0.073914, 0.010559, -0.021118], abs=1e-6
    )
    assert win.code_levels == 16
    assert win.codes[0] == [12, 2, 15, 9, 6]


def test_quantised_tail(q4):
    win = q4.read("blk.0.attn_q.weight", nrows=2, ncols=3, tail=True)
    assert win.row_ids == [286, 287]
    assert win.values[0] == pytest.approx([-0.045624, -0.022812, 0.045624], abs=1e-6)


def test_vector_matches_window(wf):
    """A full-row read and a windowed read must agree."""
    vec = wf.vector("blk.0.attn_q.weight", 0, limit=12)
    win = wf.read("blk.0.attn_q.weight", nrows=1, ncols=12)
    assert vec == pytest.approx(win.values[0], abs=1e-6)


def test_window_is_cheap_on_a_wide_table(wf):
    """A few columns must not cost a whole row."""
    win = wf.read("token_embd.weight", nrows=2, ncols=4)
    assert win.rows == 512 and win.cols == 64
    assert len(win.values) == 2 and len(win.values[0]) == 4


def test_embedding_row_for_a_token(wf):
    vec = wf.vector("token_embd.weight", 5, limit=3)
    assert vec == pytest.approx([-0.2947195, 0.5619099, 0.1753696], abs=1e-5)


def test_stats_describe_the_distribution(wf):
    st = wf.stats("blk.0.attn_q.weight")
    assert st["dtype"] == "F32"
    assert st["min"] < 0 < st["max"]
    assert st["bits_per_weight"] == pytest.approx(32.0, abs=0.01)
    assert st["sampled"] > 0
    assert st["std"] > 0


def test_quantised_stats_and_codes(q4):
    st = q4.stats("blk.0.attn_q.weight")
    assert st["dtype"] == "Q4_0"
    assert st["bits_per_weight"] == pytest.approx(4.5, abs=0.01)
    assert st["code_levels"] == 16
    assert sum(st["histogram"].values()) == st["sampled"]
    assert set(st["histogram"]) <= set(range(16))


def test_map_has_the_three_parts(wf):
    m = wf.map()
    assert [t["role"] for t in m["way_in"]] == ["embedding"]
    assert len(m["layers"]) == m["n_layers"]
    roles = [t["role"] for t in m["layers"][0]["tensors"]]
    assert "attn.q" in roles and "attn.out" in roles and "mlp.gate" in roles
    assert {t["role"] for t in m["way_out"]} == {"final_norm", "lm_head"}
    assert m["totals"]["tensor_count"] == 48
    assert m["totals"]["decodable_tensors"] == 48


def test_attention_output_is_not_mistaken_for_lm_head(wf):
    """'blk.0.attn_output.weight' contains 'output.weight' -- it is not lm_head."""
    m = wf.map()
    roles = {t["name"]: t["role"] for t in m["layers"][0]["tensors"]}
    assert roles["blk.0.attn_output.weight"] == "attn.out"
    assert [t["name"] for t in m["way_out"] if t["role"] == "lm_head"] == ["output.weight"]


def test_describe_tensor_is_plain_english():
    assert "Attention query" in describe_tensor("blk.3.attn_q.weight", 288)
    assert "vocabulary" in describe_tensor("token_embd.weight", 288)


def test_unknown_tensor_raises(wf):
    with pytest.raises(KeyError):
        wf.read("blk.99.nope.weight")


# ---------------------------------------------------------------------------
# cross-check every decoder against the reference implementation
# ---------------------------------------------------------------------------
QTYPES = [
    ("F32", 0, 1, 4, ()),
    ("F16", 1, 1, 2, ()),
    ("BF16", 30, 1, 2, ()),
    ("Q4_0", 2, 32, 18, (0,)),
    ("Q4_1", 3, 32, 20, (0, 2)),
    ("Q5_0", 6, 32, 22, (0,)),
    ("Q5_1", 7, 32, 24, (0, 2)),
    ("Q8_0", 8, 32, 34, (0,)),
    ("Q2_K", 10, 256, 84, (80, 82)),
    ("Q3_K", 11, 256, 110, (108,)),
    ("Q4_K", 12, 256, 144, (0, 2)),
    ("Q5_K", 13, 256, 176, (0, 2)),
    ("Q6_K", 14, 256, 210, (208,)),
]


@pytest.mark.parametrize("name,enum,bs,nbytes,scales", QTYPES)
def test_decoder_matches_reference(name, enum, bs, nbytes, scales):
    quants = pytest.importorskip("gguf.quants")
    np = pytest.importorskip("numpy")
    from nayan import weights as W

    rnd = random.Random(11)
    for _ in range(3):
        block = bytearray(rnd.getrandbits(8) for _ in range(nbytes))
        for off in scales:  # keep the fp16 scale factors sane
            struct.pack_into("<e", block, off, 0.02 + rnd.random() * 0.1)
        block = bytes(block)

        mine, _codes = W._DECODERS[name](block)
        ref = quants.dequantize(
            np.frombuffer(block, dtype=np.uint8), quants.GGMLQuantizationType(enum)
        ).astype(float)
        assert len(mine) == len(ref)
        assert mine == pytest.approx(list(ref), rel=1e-6, abs=1e-8)
