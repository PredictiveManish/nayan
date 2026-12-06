# Contributing

Thanks for looking. This project is small on purpose: one trace schema, four
backends, no build step in the frontend.

## Setup

```bash
git clone https://github.com/predictivemanish/nayan
cd nayan
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
pytest -q
```

The deep tests need `torch` and `transformers` and a cached copy of
`HuggingFaceTB/SmolLM2-135M-Instruct`; they skip themselves when either is
missing.

```bash
pytest -q -m "not deep"     # fast: parser, memory, API, discovery
```

## Ground rules

1. **Never invent a number.** If a backend cannot see something, it must say so
   through `Capabilities` rather than return a plausible-looking zero.
2. **Label estimates.** Computed values carry `measured: false` and a note
   explaining where they came from.
3. **Test against real bytes.** `tests/fixtures/stories260K.gguf` is a real model.
   Prefer it to a mock.
4. **No new runtime dependencies** without a good reason. The frontend has none
   on purpose: it must work offline, with the network unplugged.

## Adding a backend

See `docs/BACKENDS.md`. The short version: subclass `Backend`, fill in
`Capabilities`, return a `Trace`. If your backend cannot see attention, leave it
`False` — the dashboard will grey the panel out and explain why.

## Adding a view

Views live in `nayan/web/app.js` as `viewX(view, trace)` functions and read
only from the trace. If you need a field the trace does not carry, add it to
`nayan/trace.py` first so every backend can fill it.

## Style

- `ruff` with the repo's `pyproject.toml` settings.
- Comments explain *why*, not *what*.
- Keep the CLI output readable in an 80-column terminal.

## Reporting a bug

Include: the model id, the backend, the command or the prompt, and the full
trace if you can (`nayan run ... --save trace.json`). The trace contains
everything needed to reproduce the numbers.
