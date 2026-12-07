# nayan

**See every number inside a language model.**

You can download a model, run it, and get text back. That is a black box with a
prompt on one side and a sentence on the other.

nayan opens the box. It takes a model you already have — an Ollama model, a
Hugging Face download, a loose `.gguf`, or a hosted API — and shows you the whole
pipeline as numbers: the tokens it actually received, the attention it paid to
each of them, what every layer wanted to say next, the exact probability of every
candidate token, the token it chose, and how many bytes of memory each step cost.

![overview](docs/screenshots/01-overview.png)

## What it answers

- **How did my sentence become tokens?** Exact ids, pieces and raw bytes, from the
  model's own vocabulary — not an estimate.
- **What did it look at?** Per-layer, per-head attention weights, with the peak
  edge and the entropy of every head.
- **What did each layer think?** The logit lens: every block's output pushed
  through the final norm and the unembedding, so you can watch the answer form,
  wobble, and settle.
- **Why this word?** The full decision: 49,152 candidates → top-k → top-p → the
  RNG draw → the chosen token, with the probability of every runner-up.
- **Where did my RAM go?** Weights, KV cache, activations and overhead, separated
  and measured, with the KV-cache arithmetic spelled out for your model.
- **Is it prefill or decode?** The two phases timed separately, because they cost
  very different things.
- **What is it made of?** Open the file itself: the map of its tables, the real
  numbers in each one, and the 4-bit codes the file actually stores.

## Three lenses, honestly labelled

Not every model source can show you the same things. nayan never fakes a
panel: each run carries a `capabilities` block and the UI greys out what the
backend genuinely cannot see.

| what you can see | transformers (local weights) | ollama (local server) | cloud (any OpenAI-compatible API) |
|---|---|---|---|
| exact token ids | yes | yes (from the GGUF) | top-k only |
| full logit vector | yes | no | no |
| attention per head | yes | no | no |
| residual stream per layer | yes | no | no |
| logit lens | yes | no | no |
| KV cache | measured tensors | computed from the architecture | not observable |
| prefill / decode split | measured | measured by the server | time to first token |
| weights decoded from the file | via `gguf:` | yes (reads the blob) | no |

The rule: **numbers are measured when they can be, computed when they can be,
and marked unavailable when they cannot.**

## Install

**No terminal?** Download the binary for your computer from the
[Releases](../../releases) page and double-click it — Windows, macOS or Linux.
Full walkthrough in [docs/INSTALL.md](docs/INSTALL.md).

**One command:**

```bash
pip install nayan-llm && nayan serve
```

**From a clone** (add `[deep]` for the attention and logit-lens views):

```bash
git clone https://github.com/predictivemanish/nayan
cd nayan
pip install -e '.[deep]'
nayan serve            # or double-click start-nayan.sh / start-nayan.bat
```

> **Renamed from glassbox.** The distribution is `nayan-llm`, the command is
> `nayan`, the import is `nayan`. If you had the old one installed, remove it
> first — its console script points at a module that no longer exists:
>
> ```bash
> pip uninstall -y glassbox-llm
> pip install -e .
> ```
>
> Config and traces moved from `~/.glassbox` to `~/.nayan`, and the environment
> variables are `NAYAN_*` (`NAYAN_HOME`, `NAYAN_DTYPE`, `NAYAN_THREADS`).

Python 3.10+. The deep lens needs `torch` and `transformers`; everything else
works without them.

## Use it

```bash
nayan serve                # dashboard at http://127.0.0.1:8765
nayan scan                 # what models are on this machine?
nayan tokenize ollama:llama3.2:3b "The capital of France is"
nayan memory ollama:llama3.2:3b --tokens 8192
nayan run hf:HuggingFaceTB/SmolLM2-135M-Instruct "The capital of France is" --layers
nayan weights ollama:llama3.2:3b --list
nayan weights ollama:llama3.2:3b -t blk.0.attn_q.weight --codes
```

The CLI prints the same ledger the dashboard draws:

```
$ nayan run hf:HuggingFaceTB/SmolLM2-135M-Instruct "The capital of France is" -n 3

model      HuggingFaceTB/SmolLM2-135M-Instruct  [transformers]
prompt     35 tokens -> 3 generated
prefill    35 tokens in 1216.2 ms  (28.8 tok/s)
tokenizer  exact   attention: yes   logit lens: yes
memory     weights 513.13 MB + kv 1.71 MB = 515.53 MB at 39 tokens
attention  layer 18 head 8 peaks on position 0 ('<|im_start|>') at 1.00
  step  0  pos  35  'The'              p=31.1%  (runner-up 'B' 6.7%)
  step  1  pos  36  ' capital'         p=93.3%  (runner-up ' city' 1.3%)
  step  2  pos  37  ' of'              p=96.2%  (runner-up ' city' 0.2%)
```

## Where it finds models

nayan looks everywhere people actually keep them, and you do not have to tell
it anything:

| source | how it is found |
|---|---|
| Ollama | reads `~/.ollama/models/manifests` directly — works even when the server is down |
| Hugging Face | reads the Hub cache (`HF_HOME`, `XDG_CACHE_HOME`, `~/.cache/huggingface`) |
| loose GGUF | scans `~/models`, LM Studio folders, `~/llama.cpp/models`, `~/Downloads` |
| running servers | probes Ollama, LM Studio, vLLM and llama.cpp on their usual ports |
| cloud | any OpenAI-compatible base URL you add |

```bash
nayan download ollama llama3.2:3b
nayan download hf bartowski/Qwen2.5-7B-Instruct-GGUF --quant q4_k_m
nayan search "qwen2.5 gguf" --gguf
nayan providers add groq https://api.groq.com/openai/v1 GROQ_API_KEY
```

Keys are read from environment variables and never written to disk.

## First run

Open the dashboard with nothing configured and it walks you through three steps:
get a model (one click for a 257 MB starter that runs on any laptop), run a
prompt, then look around. Dismiss it and it stays gone.

![first run](docs/screenshots/10-first-run.png)

**Six experiments** run themselves, each set up to show one thing:

| experiment | what it shows |
|---|---|
| Watch a word form | where in the network the answer appears |
| Feel the randomness | temperature 1.2 — run it twice, get different text |
| Make it babble | temperature 2.0, every step a gamble |
| Make it certain | temperature 0.1, almost always the same token |
| Confuse it | nonsense in, a confident next token out |
| Watch memory grow | a longer answer, then the KV cache it cost |

**Guess the next token.** The model is a next-token predictor, so play it: five
candidates, one was actually chosen. Pick, get scored, next round. It teaches
what a "decision" is faster than any paragraph.

![guess](docs/screenshots/11-guess.png)

**A glossary** behind the `?` in the top bar — 22 terms in plain language, from
*token* to *KV cache*, searchable.

![glossary](docs/screenshots/12-glossary.png)

## The eight views

**Overview** — architecture, parameter count, quantisation, and a capability
matrix for the current lens.

**Tokens** — every token with its id, piece, raw bytes, hex and character
offset, as chips or as a table. A chat model never sees your sentence alone, so
a switch shows either *your text* or *what the model actually received* with the
template around it.

![tokens](docs/screenshots/02-tokens.png)

**Attention** — pick a layer, see one row per head over the key positions.
Hover a cell for the token and weight. The strip above is coloured by attention
entropy, so you can find the layers that are actually focused.

![attention](docs/screenshots/03-attention.png)

**Layers** — the logit lens, led by a finding: *"The" first appears at layer 29 ·
becomes the top choice at layer 29*. Two curves show the model sharpening (its
own confidence per layer) and the moment the answer it finally emitted enters
the picture. Below that, every layer with a probability bar on its prediction.

![layers](docs/screenshots/04-layers.png)

**Weights** — the file itself, opened. The model as a structure: way in, every
block drawn as *steady the numbers → tables that run at the same time → the one
that follows*, then way out. Click any table to read a real window of it,
decoded out of its quantisation, with a toggle for the raw stored codes.

![weights](docs/screenshots/07-weights.png)

Every number is decoded with llama.cpp's arithmetic, and the decoders are
cross-checked bit-for-bit against `gguf.quants.dequantize` in the test suite for
all thirteen types: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K,
Q4_K, Q5_K, Q6_K.

![weights codes](docs/screenshots/08-weights-codes.png)

The same table as the file really stores it: each weight is one of 16 levels
plus a scale for every 32 numbers. That histogram is the shape of a 4-bit model —
and it is why the same network at Q8 is twice the size for almost the same
output.

**Decision** — the output as a strip you click through. For each token: the
candidate list with probability bars, the funnel from the whole vocabulary to
one token, the RNG draw, entropy, KV-cache size and latency — plus a confidence
curve across the whole run, so you can see where it hesitated.

![decision](docs/screenshots/05-decision.png)

**Memory** — the four pools, the KV-cache formula with your model's numbers
substituted, and a per-layer breakdown.

![memory](docs/screenshots/06-memory.png)

**Ledger** — the raw trace as JSON. Every run is saved to `~/.nayan/traces/`
and can be downloaded and diffed.

## The arithmetic it shows you

The KV cache is the number people get wrong when they plan hardware, and it is
just multiplication:

```
bytes = 2 (K and V) x layers x kv_heads x head_dim x bytes_per_element x tokens
```

For a 7B model with grouped-query attention (28 layers, 4 KV heads, 128 head
dim, fp16):

```
2 x 28 x 4 x 128 x 2 bytes = 57,344 bytes = 56 KB per token
at 32,768 tokens      -> 1.79 GB of KV cache
```

That is why context is expensive and weights are not: the weights stay flat, and
the cache grows by 56 KB every single token you generate. nayan computes this
from the model's real architecture — from the GGUF tensor table or the loaded
config — and shows the per-layer split.

## How it works

```
    model file / server / endpoint
                │
      ┌─────────┴──────────┐
      │   nayan.gguf    │  pure-python GGUF reader: architecture,
      │                    │  tensor table, and the real tokenizer
      └─────────┬──────────┘
                │
      ┌─────────┴──────────┐
      │ nayan.backends  │  transformers | ollama | gguf | cloud
      └─────────┬──────────┘
                │  one Trace per run
      ┌─────────┴──────────┐
      │  nayan.trace    │  tokens, prefill, per-layer snapshots,
      │                    │  sampling trace, memory, capabilities
      └─────────┬──────────┘
                │
        CLI (rich)  ·  HTTP + SSE  ·  dashboard
```

The **logit lens** is the piece worth explaining. At every block, nayan takes
that block's output, applies the model's own final norm and unembedding, and
reads the top prediction. At the last layer this must reproduce the model's real
output — and there is a test that asserts exactly that, so the lens cannot drift
away from the model it claims to explain.

## How far it goes

Generation is bounded by one real thing: the context window. Past it there are no
positions left to put a token in, so the run stops and says so.

| stop reason | what it means |
|---|---|
| `end token` | the model chose to finish |
| `context full` | prompt + generated reached the window |
| `your cap` | you set a limit |
| `stopped by you` | you pressed Stop |

Nothing else is capped. A 171-token story on a 135M model, or 2,000 tokens on a
7B, both run to the model's own ending.

## Themes

Two palettes, same structure: a dark one for long sessions and a light one for
screenshots and print. The toggle is in the top bar and the choice is remembered.

![light theme](docs/screenshots/09-light.png)

## Quantisation, in one paragraph

A 4-bit model is not a smaller model — it is the same network with every weight
stored as one of 16 levels plus a scale factor per group of 32. Reading a weight
means unpacking its code and multiplying by the scale, which is what nayan
does when you open a table, and what the model does for every weight on every
token. The Weights view lets you see both halves of that: the codes the file
keeps and the floats they become.

## What it cannot do

- **Ollama cannot show attention.** The model runs in a child process behind an
  HTTP API. nayan reads the GGUF on disk for the exact tokenizer and exact
  memory numbers, and labels everything else as unavailable rather than guessing.
- **Cloud endpoints cannot show anything internal.** You get probabilities and
  timing. That is the honest ceiling.
- **A bare `.gguf` cannot generate.** You can tokenise it and measure it offline,
  but running it needs Ollama or a llama.cpp server.
- **The logit lens is an approximation** for intermediate layers. It is not a
  claim about what the model "really thinks"; it is what those activations would
  decode to through the model's own output path.
- **Long prompts are truncated in the attention view** (last 256 key positions)
  to keep the payload sane.
- **The Weights view needs a GGUF.** A Hugging Face repo keeps its weights in
  safetensors, which this does not decode yet; a cloud endpoint keeps them
  somewhere you cannot reach at all.

## Development

```bash
pip install -e '.[dev]'
pytest -q                    # 72 tests, including real-weight checks
pytest -q -m "not deep"      # skip the torch tests
```

```
nayan/
├── gguf.py            GGUF container, tensor table, BPE/SPM tokenizer
├── weights.py         decode real tensor values: 13 quantisation types
├── memory.py          KV cache and weight accounting
├── discovery.py       find models on disk, probe servers
├── downloads.py       Hub and Ollama pulls with progress
├── trace.py           the ledger schema every backend fills
├── backends/
│   ├── transformers_backend.py   attention, hidden states, logit lens, KV tensors
│   ├── ollama_backend.py         exact tokenizer + measured server timings
│   ├── cloud_backend.py          OpenAI-compatible, probabilities only
│   └── gguf_backend.py           offline: tokenizer and memory, no generation
├── server.py          FastAPI + SSE
├── cli.py             rich terminal output
└── web/               the dashboard (no build step, no CDN)
```

Tests use a real 1.1 MB llama-architecture model
([`ggml-org/models`](https://huggingface.co/ggml-org/models) `stories260K.gguf`)
so the parser is checked against genuine bytes, and a real 135M model for the
deep path.

## Roadmap

- [ ] token-level attribution (which input tokens moved this probability)
- [ ] residual-stream patching: swap one layer's output and watch the answer change
- [ ] embedding-space view of the token neighbourhood
- [ ] compare two runs side by side (temperature sweeps, seed diffs)
- [ ] export a shareable static HTML report

## License

MIT. See [LICENSE](LICENSE).
