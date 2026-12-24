"""Activation patching: the numeric core, without a tokenizer or a download.

A tiny randomly initialised Llama is enough to check the properties that matter:
the residual has the right shape, patching the last layer at the last position
reproduces the clean prediction, an invalid layer or position is a clear error,
and a recovery that would be noise is reported as none rather than as a number.
"""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from nayan.interp import (
    ExperimentStore,
    PatchResult,
    capture_residual,  # noqa: E402
    patch_score,
)


@pytest.fixture(scope="module")
def tiny_model():
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    return transformers.LlamaForCausalLM(cfg).eval()


CLEAN = [1, 2, 3, 4]
CORRUPT = [5, 6, 7, 8]


def test_capture_residual_has_the_sequence_shape(tiny_model):
    h = capture_residual(tiny_model, CLEAN, 0)
    assert tuple(h.shape) == (len(CLEAN), 32)


def test_an_invalid_layer_is_a_clear_error(tiny_model):
    with pytest.raises(ValueError, match="layer must be 0..2"):
        capture_residual(tiny_model, CLEAN, 3)


def test_a_position_outside_the_prompt_is_refused(tiny_model):
    with pytest.raises(ValueError, match="outside the corrupted prompt"):
        patch_score(tiny_model, CLEAN, CORRUPT, layer=0, position=9, target_id=0)


def test_patching_the_last_layer_reproduces_the_clean_prediction(tiny_model):
    with torch.no_grad():
        clean_logits = tiny_model(input_ids=torch.tensor([CLEAN])).logits[0, -1]
    target = int(clean_logits.argmax())
    r = patch_score(
        tiny_model, CLEAN, CORRUPT, layer=2, position=len(CORRUPT) - 1, target_id=target
    )
    assert r["recovery"] is not None
    assert r["recovery"] > 0.95, "the clean vector at the last layer is the clean answer"
    assert abs(r["patched_logit"] - r["clean_logit"]) < 0.05


def test_identical_prompts_have_no_recovery(tiny_model):
    r = patch_score(tiny_model, CLEAN, CLEAN, layer=1, position=3, target_id=0)
    assert r["recovery"] is None
    assert r["clean_prob"] == r["corrupted_prob"] == r["patched_prob"]


def test_a_recovery_that_would_be_noise_is_none_not_a_number(tiny_model):
    # pick a target the clean prompt makes *less* likely: the ratio is meaningless
    with torch.no_grad():
        clean = tiny_model(input_ids=torch.tensor([CLEAN])).logits[0, -1]
        corrupt = tiny_model(input_ids=torch.tensor([CORRUPT])).logits[0, -1]
    worse = int((corrupt.softmax(-1) > clean.softmax(-1)).nonzero()[0])
    r = patch_score(tiny_model, CLEAN, CORRUPT, layer=1, position=3, target_id=worse)
    assert r["recovery"] is None


# -- the experiment record --------------------------------------------------
def test_an_experiment_keeps_what_is_needed_to_reproduce_it(tmp_path):
    store = ExperimentStore(path=tmp_path / "exp.json")
    res = store.add(
        PatchResult(
            id="exp_1",
            created_at=1.0,
            model_id="hf:tiny",
            clean_prompt="a",
            corrupted_prompt="b",
            layer=2,
            position=3,
            target_token="x",
            target_id=7,
            n_layers=3,
            clean_prob=0.4,
            corrupted_prob=0.1,
            patched_prob=0.35,
            recovery=0.83,
            run_id="r1",
            call_id="c1",
        )
    )
    got = store.get(res.id)
    assert got["model_id"] == "hf:tiny" and got["layer"] == 2 and got["recovery"] == 0.83
    assert got["run_id"] == "r1" and got["call_id"] == "c1"
    assert store.list()[0]["id"] == "exp_1"


def test_experiments_list_newest_first_and_delete(tmp_path):
    store = ExperimentStore(path=tmp_path / "exp.json")
    store.add(PatchResult(id="exp_a", created_at=1.0))
    store.add(PatchResult(id="exp_b", created_at=2.0))
    assert [e["id"] for e in store.list()] == ["exp_b", "exp_a"]
    assert store.delete("exp_a") is True and store.delete("exp_a") is False
