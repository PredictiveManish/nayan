"""nayan.interp -- activation patching, the first causal experiment.

What it does, in three runs of the same model:

    clean prompt        -> probability of the target token
    corrupted prompt    -> probability of the target token
    corrupted + patch   -> the clean vector written into the corrupted run at
                           one layer and one position, same measurement

    recovery = (patched - corrupted) / (clean - corrupted)

A recovery near 1 means that vector at that position carries information the
model uses to produce this token. Near 0 means it does not, here.

What it does not mean: that the model "thinks" in that vector, that the vector
is the whole cause, or that one position is the only place the information
lives. Patching is an intervention on one site; it is evidence, not a proof.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class PatchResult:
    """One activation-patching experiment, kept whole."""

    id: str
    kind: str = "activation_patch"
    created_at: float = 0.0
    model_id: str = ""
    clean_prompt: str = ""
    corrupted_prompt: str = ""
    layer: int = 0
    position: int = -1          # token index in the corrupted prompt
    target_token: str = ""
    target_id: int = 0
    clean_prob: float = 0.0
    corrupted_prob: float = 0.0
    patched_prob: float = 0.0
    clean_logit: float = 0.0
    corrupted_logit: float = 0.0
    patched_logit: float = 0.0
    recovery: float | None = None
    n_layers: int = 0
    tokens_clean: list[int] = field(default_factory=list)
    tokens_corrupted: list[int] = field(default_factory=list)
    run_id: str | None = None
    call_id: str | None = None
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ExperimentStore:
    """Experiments on disk, one list, additive. No run required to exist."""

    def __init__(self, path: Path | None = None) -> None:
        home = Path(os.environ.get("NAYAN_HOME", "~/.nayan")).expanduser()
        self.path = Path(path) if path else home / "experiments.json"

    def _read(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []

    def _write(self, items: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(items, indent=1), encoding="utf-8")

    def add(self, result: PatchResult) -> PatchResult:
        if not result.id:
            result.id = "exp_" + uuid.uuid4().hex[:10]
        if not result.created_at:
            result.created_at = time.time()
        items = self._read()
        items.append(result.to_dict())
        self._write(items)
        return result

    def list(self, limit: int = 50) -> list[dict[str, Any]]:
        return list(reversed(self._read()))[:limit]

    def get(self, exp_id: str) -> dict[str, Any] | None:
        return next((e for e in self._read() if e["id"] == exp_id), None)

    def delete(self, exp_id: str) -> bool:
        items = self._read()
        keep = [e for e in items if e["id"] != exp_id]
        if len(keep) == len(items):
            return False
        self._write(keep)
        return True


# ---------------------------------------------------------------------------
# the numeric core: takes token ids, so it can be tested without a tokenizer
# ---------------------------------------------------------------------------
def capture_residual(model, ids: list[int], layer: int):
    """The residual stream after `layer` at every position: [seq, hidden].

    Read through a forward hook on the layer itself, not from
    `output_hidden_states`: the last entry of that tuple is already post-norm,
    while a patch has to write the pre-norm vector the layer actually outputs.
    Capturing and patching through the same hook keeps the two consistent.
    """
    import torch

    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        raise ValueError("this model has no decoder layers to read")
    if layer < 0 or layer >= len(layers):
        raise ValueError(f"layer must be 0..{len(layers) - 1}, got {layer}")

    captured: dict[str, object] = {}

    def hook(_module, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured["h"] = h.detach().clone()
        return out

    handle = layers[layer].register_forward_hook(hook)
    try:
        with torch.no_grad():
            model(input_ids=torch.tensor([ids], dtype=torch.long))
    finally:
        handle.remove()
    return captured["h"][0]


def _logits(model, ids: list[int]):
    import torch

    with torch.no_grad():
        return model(input_ids=torch.tensor([ids], dtype=torch.long)).logits[0]


def _logits_with_patch(model, ids: list[int], layer: int, position: int, vector):
    """Run `ids` with `vector` written into the residual stream at (layer, position)."""
    import torch

    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None or layer >= len(layers):
        raise ValueError(f"this model has no decoder layer {layer} to patch")

    handle = None

    def hook(_module, _inp, out):
        hidden = out[0] if isinstance(out, tuple) else out
        patched = hidden.clone()
        patched[0, position, :] = vector.to(patched.dtype)
        if isinstance(out, tuple):
            return (patched,) + tuple(out[1:])
        return patched

    handle = layers[layer].register_forward_hook(hook)
    try:
        with torch.no_grad():
            return model(input_ids=torch.tensor([ids], dtype=torch.long)).logits[0]
    finally:
        handle.remove()


def patch_score(model, ids_clean: list[int], ids_corrupted: list[int],
                layer: int, position: int, target_id: int) -> dict[str, float | None]:
    """Measure the target token's probability before, after and patched.

    The vector patched in is the clean run's residual at the same layer, last
    position. `position` is an index into the corrupted prompt; the default is
    its last token, which is the position that predicts the next one.
    """
    import torch

    n_layers = int(model.config.num_hidden_layers)
    if not (0 <= position < len(ids_corrupted)):
        raise ValueError(f"position {position} is outside the corrupted prompt "
                         f"({len(ids_corrupted)} tokens)")

    clean = _logits(model, ids_clean)
    corrupted = _logits(model, ids_corrupted)

    clean_vec = capture_residual(model, ids_clean, layer)[-1]
    patched = _logits_with_patch(model, ids_corrupted, layer, position, clean_vec)

    def probs_at(logits):
        # the prediction for the next token is the last position's row
        return torch.softmax(logits[-1], dim=-1)

    cp, xp, pp = probs_at(clean), probs_at(corrupted), probs_at(patched)
    clean_p, corr_p, patch_p = (float(cp[target_id]), float(xp[target_id]),
                                float(pp[target_id]))

    denom = clean_p - corr_p
    # a recovery only means something when the clean prompt actually raises the
    # target's probability. If it does not, the ratio is noise dressed as a
    # number, so report none rather than something that looks precise.
    if denom <= 1e-9:
        recovery = None
    else:
        recovery = (patch_p - corr_p) / denom

    return {
        "clean_prob": clean_p, "corrupted_prob": corr_p, "patched_prob": patch_p,
        "clean_logit": float(clean[-1, target_id]),
        "corrupted_logit": float(corrupted[-1, target_id]),
        "patched_logit": float(patched[-1, target_id]),
        "recovery": recovery,
    }


# ---------------------------------------------------------------------------
# the experiment: model id in, PatchResult out
# ---------------------------------------------------------------------------
def activation_patch(model_id: str, clean: str, corrupted: str, layer: int,
                     target: str, position: int | None = None,
                     run_id: str | None = None, call_id: str | None = None) -> PatchResult:
    """Run one patching experiment against a Hugging Face model."""
    from .backends import open_backend

    backend = open_backend("transformers")
    model, tok, _info = backend.load(model_id)

    ids_clean = tok(clean, add_special_tokens=False)["input_ids"]
    ids_corrupt = tok(corrupted, add_special_tokens=False)["input_ids"]
    if not ids_clean or not ids_corrupt:
        raise ValueError("both prompts must tokenise to at least one token")

    target_ids = tok(target, add_special_tokens=False)["input_ids"]
    if not target_ids:
        raise ValueError("the target token is empty")
    target_id = int(target_ids[0])

    pos = len(ids_corrupt) - 1 if position is None else position
    n_layers = int(model.config.num_hidden_layers)

    scored = patch_score(model, ids_clean, ids_corrupt, layer, pos, target_id)

    return PatchResult(
        id="exp_" + uuid.uuid4().hex[:10],
        created_at=time.time(),
        model_id=model_id,
        clean_prompt=clean,
        corrupted_prompt=corrupted,
        layer=layer,
        position=pos,
        target_token=target,
        target_id=target_id,
        n_layers=n_layers,
        tokens_clean=ids_clean,
        tokens_corrupted=ids_corrupt,
        run_id=run_id,
        call_id=call_id,
        note=("recovery = (patched - corrupted) / (clean - corrupted) on the "
              "target token's probability at the final position; one site, "
              "evidence not proof"),
        **scored,
    )
