"""The ledger schema: one shape, every backend."""

import json

from nayan.trace import (
    Candidate,
    Capabilities,
    DecodeStep,
    Ledger,
    TokenRecord,
    Trace,
    entropy_bits,
    softmax,
)


def test_softmax_normalises():
    p = softmax([1.0, 2.0, 3.0])
    assert abs(sum(p) - 1.0) < 1e-9
    assert p[2] > p[1] > p[0]


def test_entropy_of_certainty_is_zero():
    assert entropy_bits([1.0, 0.0, 0.0]) == 0.0


def test_entropy_of_uniform():
    assert abs(entropy_bits([0.25] * 4) - 2.0) < 1e-9


def test_trace_roundtrips_through_json():
    tr = Trace(model_id="gguf:x", model_name="x", backend="gguf", prompt="hi")
    tr.tokens.append(TokenRecord(index=0, id=5, text="hi", prob=0.5))
    tr.steps.append(
        DecodeStep(
            step=0,
            position=1,
            candidates=[Candidate(id=7, text=" there", prob=0.9, chosen=True)],
            chosen=TokenRecord(index=1, id=7, text=" there", source="generated"),
        )
    )
    blob = tr.to_json()
    back = json.loads(blob)
    assert back["tokens"][0]["id"] == 5
    assert back["steps"][0]["candidates"][0]["text"] == " there"
    assert back["capabilities"]["attention"] is False


def test_narrative_mentions_the_choice():
    tr = Trace(model_id="m", model_name="m", backend="gguf", prompt="p")
    tr.steps.append(
        DecodeStep(
            step=0,
            position=1,
            candidates=[
                Candidate(id=1, text=" a", prob=0.8, chosen=True),
                Candidate(id=2, text=" b", prob=0.2),
            ],
            chosen=TokenRecord(index=1, id=1, text=" a", prob=0.8, source="generated"),
        )
    )
    text = tr.narrative()
    assert "step  0" in text
    assert "runner-up" in text


def test_ledger_writes_jsonl(tmp_path):
    path = tmp_path / "run.jsonl"
    with Ledger(str(path)) as led:
        led.emit("tokenized", n=3)
        led.emit("step", step=0)
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["kind"] == "tokenized"


def test_capabilities_serialise():
    c = Capabilities(attention=True, logprobs="full")
    assert c.to_dict()["attention"] is True
