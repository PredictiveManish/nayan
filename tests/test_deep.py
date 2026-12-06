"""The deep backend, against real weights.

These tests are the proof that nayan's core claim holds: that the numbers it
shows are the model's own numbers. The strongest check is the logit lens -- at
the final layer it must reproduce the model's actual next-token distribution,
because it is the same weights and the same unembedding.
"""

import math

import pytest

from nayan.backends.base import RunParams

pytestmark = pytest.mark.deep

MODEL = "hf:HuggingFaceTB/SmolLM2-135M-Instruct"


def _available():
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except Exception:
        return False
    from nayan.discovery import hf_cache_root
    root = hf_cache_root()
    if not root.is_dir():
        return False
    return any("SmolLM2-135M-Instruct" in p.name for p in root.glob("models--*"))


@pytest.fixture(scope="module")
def backend():
    if not _available():
        pytest.skip("torch/transformers or the test model is not available")
    from nayan.backends.transformers_backend import TransformersBackend
    return TransformersBackend()


@pytest.fixture(scope="module")
def greedy_run(backend):
    return backend.run(MODEL, "The capital of France is", RunParams(max_new_tokens=3, temperature=0.0))


def test_capabilities_are_fully_on(greedy_run):
    c = greedy_run.capabilities
    assert c.attention and c.hidden_states and c.logit_lens and c.kv_tensors
    assert c.logprobs == "full"


def test_every_layer_is_recorded(greedy_run):
    card = greedy_run.model_card
    assert len(greedy_run.prefill.layers) == card["n_layers"]
    for layer in greedy_run.prefill.layers:
        assert layer.hidden_norm > 0
        assert layer.attn_entropy_bits >= 0
        assert layer.logit_lens


def test_attention_matrix_has_the_right_shape(greedy_run):
    a = greedy_run.prefill.attention
    card = greedy_run.model_card
    assert a["n_layers"] == card["n_layers"]
    assert a["n_heads"] == card["n_heads"]
    # prefill attention covers the prompt only; later steps extend the cache
    assert a["n_keys"] == a["query_position"] + 1
    assert a["query_position"] == greedy_run.prefill.n_tokens - 1
    for layer_rows in a["rows"]:
        assert len(layer_rows) == card["n_heads"]
        for head in layer_rows:
            assert len(head) == a["n_keys"]
            assert all(0.0 <= w <= 1.0 for w in head)
            assert abs(sum(head) - 1.0) < 0.01   # attention is a distribution


def test_attention_peak_points_at_a_real_token(greedy_run):
    peak = greedy_run.prefill.attention["peak"]
    assert 0 <= peak["position"] < len(greedy_run.tokens)
    assert peak["token"] == greedy_run.tokens[peak["position"]].text
    assert peak["weight"] > 0


def test_logit_lens_reproduces_the_model_at_the_last_layer(greedy_run):
    """The decisive check: layer L's lens must equal what the model actually said."""
    final_layer = greedy_run.prefill.layers[-1]
    model_choice = greedy_run.prefill.candidates[0]
    lens_choice = final_layer.logit_lens[0]
    assert lens_choice["id"] == model_choice.id, (
        "logit lens disagrees with the model's own output -- the lens is wired wrong"
    )
    assert math.isclose(lens_choice["prob"], model_choice.prob, rel_tol=0.02)


def test_kv_cache_grows_by_the_formula(greedy_run):
    mem = greedy_run.memory
    n_layers = mem["n_layers"]
    kv_heads = mem["n_kv_heads"]
    head_dim = mem["head_dim"]
    expected_per_token = 2 * n_layers * kv_heads * head_dim * 4   # float32 on CPU
    assert mem["kv_bytes_per_token"] == expected_per_token
    first, last = greedy_run.steps[0], greedy_run.steps[-1]
    assert last.kv_bytes > first.kv_bytes
    assert last.kv_bytes - first.kv_bytes == expected_per_token * (len(greedy_run.steps) - 1)


def test_greedy_is_deterministic_and_marked(backend, greedy_run):
    for step in greedy_run.steps:
        assert step.sampling.method == "greedy"
        assert step.chosen.id == step.candidates[0].id
        assert step.chosen.id == max(step.candidates, key=lambda c: c.prob).id


def test_sampling_trace_explains_the_filter(backend):
    trace = backend.run(MODEL, "Once upon a time", RunParams(
        max_new_tokens=2, temperature=0.8, top_p=0.9, top_k=50, seed=7))
    first = trace.steps[0].sampling
    assert first.method == "sample"
    assert first.rng_draw is not None
    assert first.kept_after_top_p <= first.kept_after_top_k
    assert 0 < first.kept_after_top_p < first.vocab_size
    assert first.entropy_bits > 0
    # a seed must reproduce the run exactly
    again = backend.run(MODEL, "Once upon a time", RunParams(
        max_new_tokens=2, temperature=0.8, top_p=0.9, top_k=50, seed=7))
    assert again.output_text == trace.output_text


def test_token_records_carry_bytes_and_ids(greedy_run):
    for tok in greedy_run.tokens:
        assert tok.id >= 0
        assert tok.n_bytes == len(tok.bytes)
        assert tok.text is not None


def test_prefill_candidates_serialise(greedy_run):
    blob = greedy_run.to_dict()
    assert blob["prefill"]["candidates"]
    assert "prob" in blob["prefill"]["candidates"][0]


def test_timing_is_split(greedy_run):
    t = greedy_run.timing
    assert t["prefill_ms"] > 0
    assert t["total_ms"] >= t["prefill_ms"]
    assert greedy_run.prefill.n_tokens == len(greedy_run.tokens) - len(greedy_run.steps)
