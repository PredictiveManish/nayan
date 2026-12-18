"""A loaded model is the biggest thing this process owns, so it has a lifetime.

The rule: drop a model that nobody has touched for a while, but never while a
run is using it. These tests drive the reaper directly with a stub, so they need
no torch and no real weights.
"""

import time

import pytest

from nayan.backends.transformers_backend import TransformersBackend


@pytest.fixture()
def backend():
    b = TransformersBackend()
    b._cache["stub"] = (object(), object(), {"stub": True})
    b._last_used["stub"] = time.time()
    return b


def test_a_fresh_model_is_not_reaped(backend):
    assert backend._reap_once() == []
    assert "stub" in backend._cache


def test_an_idle_model_is_dropped(backend):
    backend._last_used["stub"] = time.time() - 10_000
    gone = backend._reap_once()
    assert gone == ["stub"]
    assert "stub" not in backend._cache
    assert "stub" not in backend._last_used


def test_a_model_in_use_is_never_dropped(backend):
    backend._last_used["stub"] = time.time() - 10_000
    backend._busy = 1
    assert backend._reap_once() == []
    assert "stub" in backend._cache, "the reaper pulled the model out of a live run"


def test_tokenizer_cache_is_not_treated_as_a_model(backend):
    backend._cache["tok:something"] = (None, object(), {"tokenizer_only": True})
    backend._last_used["tok:something"] = time.time()
    assert backend.loaded() == ["stub"]


def test_reaping_is_idempotent(backend):
    backend._last_used["stub"] = time.time() - 10_000
    assert backend._reap_once() == ["stub"]
    assert backend._reap_once() == []


def test_return_memory_is_silent_off_glibc():
    from nayan.backends.transformers_backend import _return_memory

    _return_memory()
