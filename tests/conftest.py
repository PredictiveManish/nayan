"""Shared test setup.

`tests/fixtures/stories260K.gguf` is a real 1.1 MB llama-architecture model
(5 layers, 64 hidden, 512-token SentencePiece vocab) published by ggml-org.
It is small enough to commit and real enough that every parser path is
exercised against genuine bytes rather than a mock.
"""

from pathlib import Path

import pytest

try:
    import resource
except ImportError:  # The resource module is unavailable on Windows.
    resource = None

FIXTURES = Path(__file__).parent / "fixtures"
TINY_GGUF = FIXTURES / "stories260K.gguf"


def pytest_configure(config):
    # Some containers cap virtual address space; torch needs more than 1.5 GB.
    if resource is not None:
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_AS)
            if hard == resource.RLIM_INFINITY and soft != resource.RLIM_INFINITY:
                resource.setrlimit(resource.RLIMIT_AS, (resource.RLIM_INFINITY, hard))
        except (ValueError, OSError):
            pass


@pytest.fixture(scope="session")
def tiny_gguf() -> Path:
    if not TINY_GGUF.is_file():
        pytest.skip("fixture model missing")
    return TINY_GGUF


@pytest.fixture(scope="session")
def tiny_model_id(tiny_gguf) -> str:
    return f"gguf:{tiny_gguf}"


@pytest.fixture(scope="session")
def tiny_tokenizer(tiny_gguf):
    from nayan.gguf import read_tokenizer
    return read_tokenizer(tiny_gguf)
