# Backends

A backend is a lens. Each one trades depth for reach.

## `transformers` — the deep lens

Loads the model with its real weights and keeps what a normal inference call
throws away.

```bash
pip install -e '.[deep]'
nayan run hf:HuggingFaceTB/SmolLM2-135M-Instruct "hello" --layers
```

What it captures, and how:

| signal | mechanism |
|---|---|
| attention weights | `attn_implementation="eager"` + `output_attentions=True` |
| residual stream | `output_hidden_states=True`, one entry per block |
| logit lens | final norm + `lm_head` applied to each block's output |
| KV cache | `cache.layers[i].keys/.values` — real tensors, byte-exact |
| prefill/decode split | one forward for the prompt, one per generated token |

Notes:

- **Eager attention is required.** PyTorch's fused SDPA kernels do not materialise
  the attention matrix, so nayan loads with `attn_implementation="eager"`. That
  is slower than SDPA; it is the price of seeing the weights.
- **dtype defaults to float32 on CPU** and bfloat16 elsewhere. Override with
  `NAYAN_DTYPE=float16`.
- **Models are cached in memory** per process, so the second run does not reload.
- Any `AutoModelForCausalLM` works. Models with sliding-window attention report
  their own cache sizes.

## `ollama` — the local server

```bash
ollama serve
nayan run ollama:llama3.2:3b "hello"
```

Ollama runs the model in a child process and exposes an HTTP API, so attention
and hidden states are out of reach. What nayan does instead:

- reads the **GGUF blob on disk** to rebuild the exact tokenizer and the exact
  architecture — no guessing, and no server needed for tokenisation;
- uses the server's own `prompt_eval_duration` / `eval_duration` for a real
  prefill/decode split;
- requests `logprobs` + `top_logprobs` per token, falling back gracefully if the
  build is too old.

Everything it cannot see is marked unavailable in `capabilities`.

## `cloud` — any OpenAI-compatible endpoint

```bash
export GROQ_API_KEY=...
nayan providers add groq https://api.groq.com/openai/v1 GROQ_API_KEY
nayan run cloud:groq:llama-3.1-8b-instant "hello"
```

Works with OpenAI, Groq, Together, OpenRouter, DeepSeek, Mistral, Fireworks, and
local servers that imitate them (vLLM, LM Studio, llama.cpp, Ollama's `/v1`).

You get: exact prompt token counts, time to first token, per-token latency, and
the probability of every returned token plus its top-k alternatives.

You do not get: weights, attention, KV cache. They are on someone else's machine.

Keys live in environment variables. `nayan providers list` shows which
variables it is looking for; nothing is ever written to the config file.

## `gguf` — a file, offline

```bash
nayan tokenize gguf:~/models/qwen2.5-7b-q4_k_m.gguf "hello"
nayan memory   gguf:~/models/qwen2.5-7b-q4_k_m.gguf --tokens 32768
```

No server, no torch, no weights in RAM: only the header is read. Enough for exact
tokenisation, exact parameter counts, and exact KV-cache arithmetic — which is
what most people want before deciding whether a model will fit.

Generation needs a runtime; the backend says so instead of failing obscurely.

## Weights are a separate axis

The Weights view is not a backend: it reads a GGUF file directly, so it works for
`gguf:` and `ollama:` models whatever else is installed — no torch, no server, no
GPU. It decodes thirteen quantisation types with llama.cpp's arithmetic and lets
you see the raw codes as well as the floats.

## Adding your own

Subclass `nayan.backends.base.Backend`, implement `describe`, `tokenize` and
`run`, and register it in `nayan/backends/__init__.py`. Fill in
`Capabilities` honestly — the UI reads it to decide what to draw and what to grey
out.
