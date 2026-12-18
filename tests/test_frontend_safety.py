"""Every model-derived string that reaches innerHTML must be escaped.

The dashboard builds its panels from a trace, and a trace contains text the
model chose -- which is to say, text an attacker can influence by handing you a
model. This is a lint, not a browser test: it reads app.js and fails on any
interpolation of a string-shaped value that is not wrapped in esc().
"""

import re
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parent.parent / "nayan" / "web" / "app.js"

# things that hold model output, user input, filenames or server messages
RISKY = (
    ".text",
    ".token",
    ".piece",
    ".name",
    ".message",
    ".error",
    ".detail",
    ".title",
    ".prompt",
    ".output_text",
    ".rendered_prompt",
    ".label",
    ".description",
    ".why",
    ".dtype",
    ".architecture",
)

# markers that mean "we are writing markup on purpose, from constants"
SAFE_CALLS = ("esc(", "fmtBytes(", "fmtPct(", "fmtCount(", "Number(", "Math.")


def _esc_spans(src: str) -> list[tuple[int, int]]:
    """Character ranges covered by an esc(...) call, by paren matching."""
    spans = []
    for m in re.finditer(r"\besc\(", src):
        depth, i = 0, m.start() + 3
        while i < len(src):
            if src[i] == "(":
                depth += 1
            elif src[i] == ")":
                depth -= 1
                if depth == 0:
                    spans.append((m.start(), i))
                    break
            i += 1
    return spans


def _inside(pos: int, spans) -> bool:
    return any(a <= pos <= b for a, b in spans)


def _statements(src: str):
    """Yield (line_number, statement_text) for each ...innerHTML = ...;"""
    for m in re.finditer(r"innerHTML\s*=", src):
        end = src.find(";\n", m.end())
        if end == -1:
            end = min(len(src), m.end() + 4000)
        line = src[: m.start()].count("\n") + 1
        yield line, src[m.start() : end]


@pytest.fixture(scope="module")
def source():
    if not APP.is_file():
        pytest.skip("app.js not found")
    return APP.read_text(encoding="utf-8")


def test_no_unescaped_model_text_in_innerhtml(source):
    spans = _esc_spans(source)
    problems = []
    for line, stmt in _statements(source):
        for m in re.finditer(r"(?:\+\s*|(?:\$\{))([A-Za-z_$][\w.$\[\]()'\" ]*)", stmt):
            expr = m.group(1).strip()
            if not any(tag in expr for tag in RISKY):
                continue
            if any(call in expr for call in SAFE_CALLS):
                continue
            if _inside(m.start() + stmt_offset(source, line), spans):
                continue
            problems.append((line, expr, stmt.strip()[:90].replace("\n", " ")))
    assert not problems, "unescaped model text in innerHTML:\n" + "\n".join(
        f"  line {ln}: {expr}\n      {txt}" for ln, expr, txt in problems
    )


def stmt_offset(src: str, line: int) -> int:
    """Character offset where a 1-based line begins."""
    if line <= 1:
        return 0
    idx = 0
    for _ in range(line - 1):
        nxt = src.find("\n", idx)
        if nxt == -1:
            break
        idx = nxt + 1
    return idx


def test_esc_handles_every_dangerous_character(source):
    """The escaper itself: if this is wrong, nothing above it matters."""
    start = source.find("const esc = (s) =>")
    assert start != -1, "esc() not found in app.js"
    # take a window: the body contains ';' inside the entities themselves
    body = source[start : start + 400]
    for ch, entity in (("&", "amp"), ("<", "lt"), (">", "gt"), ('"', "quot"), ("'", "#39")):
        assert entity in body, f"esc() does not escape {ch!r}"


def test_no_raw_html_sinks(source):
    """insertAdjacentHTML / outerHTML / document.write bypass the rule entirely."""
    for bad in ("insertAdjacentHTML", "outerHTML", "document.write"):
        assert bad not in source, f"{bad} found in app.js; use textContent instead"


def test_token_header_is_sent_on_every_api_call(source):
    """A fetch that forgets the token is a broken feature waiting to happen."""
    # api() merges the header into opts, so its own fetch passes opts along
    assert "authHeaders(opts.headers)" in source, "api() no longer merges the session token"

    for call in re.findall(r"fetch\(([^;]{0,200})", source):
        ok = "authHeaders" in call or call.strip().startswith("path, opts")
        assert ok, f"fetch without the session token: {call[:80]}"
