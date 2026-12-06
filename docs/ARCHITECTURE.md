# Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│  sources                                                             │
│  ~/.ollama/models · HF cache · *.gguf · localhost:11434 · any /v1    │
└───────────────┬──────────────────────────────────────────────────────┘
                │
        discovery.scan_all()          one flat list of ModelRef
                │
        backends.open_backend()       transformers | ollama | gguf | cloud
                │
                │  .tokenize()  -> list[TokenRecord]
                │  .run()       -> Trace          (on_event: streaming)
                │
        trace.Trace                   the ledger
                │
   ┌────────────┴─────────────┐
   │                          │
cli.py (rich)          server.py (FastAPI + SSE)
   │                          │
   └── terminal            web/ (vanilla JS, no build)
```

## The one rule

Everything crosses a single boundary: `Trace`. A backend that can see attention
fills it in; one that cannot leaves it `None` and says so in `Capabilities`. The
UI never special-cases a backend — it renders what is present and greys what is
not.

## Why the weights view matters

Everything else watches a model *run*. The weights view opens the file, which is
the one place where a model stops being a black box even when you cannot run it:
you can read a 4-bit table from a laptop that could never load the model.

## Why a pure-python GGUF reader

`gguf.py` is ~700 lines with no dependencies. It buys three things that no API
gives you:

1. **exact tokenisation offline** — the vocabulary and merge table are in the file;
2. **exact memory** — the tensor table *is* the byte count;
3. **speed** — only the header is read, so a 40 GB model costs the same as a
   40 MB one.

## Streaming

`/api/run/stream` returns server-sent events. The backend's `on_event` callback
pushes `tokenized` and `step` events as they happen, so the Decision view fills
in token by token instead of waiting for the whole run. The final `trace` event
carries the complete ledger.

## Failure behaviour

- Discovery never raises: a corrupt store is an entry in `errors`, not a crash.
- Backends raise `BackendError` with a message written for a human — what failed,
  and the command that fixes it.
- The API maps those to HTTP 400; the dashboard shows them in a toast.
