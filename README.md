# nayan

**See every number inside a language model.** Point nayan at an Ollama pull, a Hugging Face download, a loose `.gguf`, or an OpenAI-compatible API and inspect one inference locally — no account, no telemetry.

![the dashboard](https://raw.githubusercontent.com/PredictiveManish/nayan/main/docs/screenshots/00-home.png)

```bash
pip install nayan && nayan watch
```

Add `[deep]` (`pip install 'nayan[deep]'`) for torch-backed per-head attention and the logit lens. No terminal? See [docs/INSTALL.md](https://github.com/PredictiveManish/nayan/blob/main/docs/INSTALL.md) for standalone binaries.

### Five screens, not twenty

| | what it answers |
|---|---|
| **Watch** | What did it just do? Your text becomes tokens, the tokens pass through every block, one token is chosen — step by step. |
| **Inside** | Where did that come from? The tokens it saw, the attention it paid, what each layer wanted to say. |
| **Weights** | What is actually in the file? 13 quantisation formats decoded straight from disk, bit-exact. |
| **Cost** | What did it cost? KV-cache arithmetic per token, measured against a real run. |
| **Choice** | Why *this* word? Every candidate, the filtering, the RNG draw, the entropy. |

Everything runs locally. No account, no telemetry, nothing sent anywhere.

### Experiments, not just pictures

`nayan patch` runs activation patching: a clean prompt, a corrupted prompt, and
the corrupted prompt with the clean residual written in at one layer and one
position. The recovery score is `(patched - corrupted) / (clean - corrupted)`.

```bash
nayan patch --model hf:HuggingFaceTB/SmolLM2-135M-Instruct \
  --clean "The capital of France is" --corrupted "The capital of Germany is" \
  --layer 20 --target " Paris"
```

Every experiment is stored with its model, prompts, layer, position and the
three measurements, and listed by `GET /api/experiments`.

### And a gateway, for agents

`nayan watch --gateway` makes Nayan an OpenAI-compatible endpoint: register a
few models, set rules like *coding → qwen*, point an existing agent at it, and
every call is recorded — with the routing decision that chose the model, a
timeline, and the option to replay or save a regression case.

```python
client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="nayan-...")
client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "write a binary search"}],
    extra_headers={"X-Nayan-Task": "coding", "X-Nayan-Run": "session-42"},
)
```

---

## Install

**No terminal?** Download the binary for your computer from the
[Releases](https://github.com/PredictiveManish/nayan/releases) page and double-click it - Windows, macOS or Linux.
Full walkthrough, including the macOS "Open Anyway" step, in
[docs/INSTALL.md](https://github.com/PredictiveManish/nayan/blob/main/docs/INSTALL.md).

**One command:**

```bash
pip install nayan && nayan watch
```

**From a clone** - `[deep]` adds torch and transformers for the attention and
logit-lens views:

```bash
git clone https://github.com/predictivemanish/nayan
cd nayan
pip install -e '.[deep]'
nayan watch
```

Python 3.10+. Without `[deep]` you still get tokens, memory, the weights inside
the file, the decision view and any Ollama model - just not the per-layer panels.

## First run

Open the dashboard with nothing configured and it walks you through three steps:
get a model (one click for a 257 MB starter, or pull an Ollama / GGUF model),
run a prompt, then look around. Dismiss it and it stays gone. Running the
257 MB Hugging Face starter requires `[deep]` (`pip install 'nayan[deep]'`);
Ollama and `.gguf` inspection work without it.

![first run](https://raw.githubusercontent.com/PredictiveManish/nayan/main/docs/screenshots/01-first-run.png)

**Six experiments** run themselves, each set up to show one thing:

| experiment | what it shows |
|---|---|
| Watch a word form | where in the network the answer appears |
| Feel the randomness | temperature 1.2 - run it twice, get different text |
| Make it babble | temperature 2.0, every step a gamble |
| Make it certain | temperature 0.1, almost always the same token |
| Confuse it | nonsense in, a confident next token out |
| Watch memory grow | a longer answer, then the KV cache it cost |

**Guess the next token.** The model is a next-token predictor, so play it: five
candidates, one was actually chosen. Pick, get scored, next round.

**A glossary** behind the `?` in the top bar - 22 terms in plain language, from
*token* to *KV cache*, searchable.

![glossary](https://raw.githubusercontent.com/PredictiveManish/nayan/main/docs/screenshots/12-glossary.png)

## The nine views

**Live** - the whole pipeline as five boxes: your text, its tokens, the blocks
it passes through, the candidates scored, the one chosen. Play, pause, step, or
scrub; the block stack animates a sweep down the layers on each token. A
loop-back arrow shows the run starting again with one more token.

**Overview** - architecture, parameters, quantisation, and an honest capability
matrix for the current lens.

![overview](https://raw.githubusercontent.com/PredictiveManish/nayan/main/docs/screenshots/03-overview.png)

**Tokens** - every token as a chip or a table, with id, piece, bytes, hex and
offset. A switch shows either *your text* or *what the model actually received*:
with a chat template your 5 tokens become 43, and hiding that is misleading.

![tokens](https://raw.githubusercontent.com/PredictiveManish/nayan/main/docs/screenshots/04-tokens.png)

**Attention** - pick a layer, one row per head over the key positions. Each head
is scaled to its own maximum by default, because raw attention weights are tiny;
an *absolute* toggle keeps the real 0–1 numbers when you want to compare heads.

![attention](https://raw.githubusercontent.com/PredictiveManish/nayan/main/docs/screenshots/05-attention.png)

**Layers** - the logit lens, led by a finding: *"The" first appears at layer 29 ·
becomes the top choice at layer 29*. Two curves show the model sharpening and
the moment the answer it finally emitted enters the picture.

![layers](https://raw.githubusercontent.com/PredictiveManish/nayan/main/docs/screenshots/06-layers.png)

**Weights** - the file itself, opened. Way in, every block drawn as *steady the
numbers → tables that run at the same time → the one that follows*, way out.
Click any table to read a real window of it, with a toggle for the raw codes.

![weights](https://raw.githubusercontent.com/PredictiveManish/nayan/main/docs/screenshots/07-weights.png)

The same table as the file really stores it - each weight one of 16 levels plus
a scale for every 32 numbers:

![weights as codes](https://raw.githubusercontent.com/PredictiveManish/nayan/main/docs/screenshots/08-weights-codes.png)

Decoders are cross-checked bit-for-bit against `gguf.quants.dequantize` for all
thirteen types: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K,
Q5_K, Q6_K.

**Decision** - the output as a strip you click through. For each token: the
candidates with bars, the funnel from the whole vocabulary to one token, the RNG
draw, entropy, KV-cache size and latency - plus a confidence curve across the
run, so you can see where it hesitated.

![decision](https://raw.githubusercontent.com/PredictiveManish/nayan/main/docs/screenshots/09-decision.png)

**Memory** - the four pools, the KV-cache formula with your model's numbers
substituted, and a per-layer breakdown.

![memory](https://raw.githubusercontent.com/PredictiveManish/nayan/main/docs/screenshots/10-memory.png)

**Ledger** - the raw trace as JSON. Every run is saved to `~/.nayan/traces/`.

## Themes

Two palettes, same structure. The toggle is in the top bar and the choice is
remembered.

![light theme](https://raw.githubusercontent.com/PredictiveManish/nayan/main/docs/screenshots/13-light.png)

## What it costs to run

Measured on a 2-core CPU machine, watching a 135M model:

| state | memory |
|---|---|
| dashboard + API, idle | **38 MB** |
| after a deep run (weights loaded) | 873 MB |
| three minutes after that run | **286 MB** - the model is released, not held |

| install | size |
|---|---|
| `pip install nayan` | **68 MB** |
| `+ [deep]` | ~900 MB (torch) |
| nayan's own code | **396 KB** |

A model nobody has touched for three minutes is dropped and its memory handed
back to the operating system (`NAYAN_MODEL_IDLE_SECONDS`), so opening a model
here does not mean holding a second copy while Ollama runs the same one. Watching
an Ollama model costs about 40 MB, because it is an HTTP client.

## Gateway: route between models and watch your agent

`nayan watch --gateway` turns Nayan into an OpenAI-compatible endpoint you can
point an existing agent at. Same path, same body, same streaming — you just get
a record of every call, and control over which model answers.

```python
client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="nayan-...")
r = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "write a binary search"}],
    extra_headers={"X-Nayan-Task": "coding", "X-Nayan-Run": "session-42"},
)
```

- **Routing you define** — task → model rules, a default, a fallback. Every call
  records which rule fired and why: *"task 'coding' matched a rule pointing at
  'qwen' (priority 10)"*.
- **Runs** — calls sharing an `X-Nayan-Run` header group into one execution, with
  a chronological timeline: routing decision, model request, response, tool
  request. Events nayan *observed* are marked separately from those an
  integration *reported*.
- **Investigate a call** — replay its prompt through a model nayan can open. This
  is always a **reproduction**: a new inference, not the internals of the
  original execution, and the UI says so. The trace is persisted, so the id you
  are given resolves.
- **Replay and compare**, then **save a regression case** — self-contained, so it
  keeps working after the run it came from is deleted — and re-run it from the
  Regressions tab.
- **Privacy** — keys are never written to disk, headers are redacted, bodies can
  be turned off, runs expire.

![gateway](https://raw.githubusercontent.com/PredictiveManish/nayan/main/docs/screenshots/14-gateway.png)

Full details in [docs/GATEWAY.md](https://github.com/PredictiveManish/nayan/blob/main/docs/GATEWAY.md).

## Three lenses, honestly labelled

Not every source can show the same things. Each run carries a `capabilities`
block, and the UI greys out what a backend genuinely cannot see rather than
drawing an empty panel.

| what you can see | transformers (local weights) | ollama | cloud (OpenAI-compatible) | gguf (offline) |
|---|---|---|---|---|
| exact token ids | yes | yes (from the GGUF) | top-k only | yes |
| full logit vector | yes | no | no | no |
| attention per head | yes | no | no | no |
| residual stream | yes | no | no | no |
| logit lens | yes | no | no | no |
| KV cache | measured tensors | computed | not observable | computed |
| weights decoded from the file | via `gguf:` | yes | no | yes |
| prefill / decode split | measured | measured | time to first token | - |
| can generate | yes | yes | yes | no |

**Numbers are measured when they can be, computed when they can be, and marked
unavailable when they cannot.**

## Where it finds models

| source | how it is found |
|---|---|
| Ollama | reads `~/.ollama/models/manifests` directly - works with the server off |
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

## It runs until the model stops

There is no token cap by default. Generation ends when the model emits its end
token, or when the context window is full, and the trace records which:

| stop reason | what it means |
|---|---|
| `end token` | the model chose to finish |
| `context full` | prompt + generated reached the window |
| `your cap` | you set a limit |
| `stopped by you` | you pressed Stop |

Set a ceiling when you want one - `-n 200` on the CLI, or a number in the
*max tokens* box (blank means *auto*).

## The command line

```
nayan scan                 what models are on this machine?
nayan tokenize             how does this model see my text?
nayan memory               where do the bytes go, at any context length?
nayan run                  one inference, every decision explained
nayan weights              the numbers inside the file
nayan download             pull from the Hub or Ollama
nayan search               find a model on the Hub
nayan providers            cloud endpoints
nayan watch                the dashboard
nayan backends             which lenses are usable right now
nayan capabilities         what each backend can and cannot see
```

```
$ nayan run hf:HuggingFaceTB/SmolLM2-135M-Instruct "The capital of France is"

model      HuggingFaceTB/SmolLM2-135M-Instruct  [transformers]
prompt     35 tokens -> 8 generated
prefill    35 tokens in 1278.9 ms  (27.4 tok/s)
tokenizer  exact   attention: yes   logit lens: yes
stopped    the model emitted its end token
memory     weights 513 MB + kv 1.89 MB = 516 MB at 43 tokens
attention  layer 18 head 8 peaks on position 0 ('<|im_start|>') at 1.00
  step  0  pos  35  'The'              p=31.1%  (runner-up 'B' 6.7%)
  step  1  pos  36  ' capital'         p=93.3%  (runner-up ' city' 1.3%)
  step  2  pos  37  ' of'              p=96.2%  (runner-up ' city' 2.6%)
  step  3  pos  38  ' France'          p=98.8%  (runner-up ' the' 0.5%)
  step  4  pos  39  ' is'              p=90.5%  (runner-up ',' 7.1%)
  step  5  pos  40  ' Paris'           p=55.4%  (runner-up ' not' 4.7%)
  step  6  pos  41  '.'                p=83.7%  (runner-up ',' 14.3%)
  step  7  pos  42  '<|im_end|>'       p=83.0%  (runner-up ' It' 3.1%)
```

## Security

The server holds API keys and reads files from your disk, so it is locked to the
machine it runs on:

- **no CORS** - the dashboard is same-origin, so no other website can call the API;
- **Host allowlist** - anything but `localhost` / `127.0.0.1` gets a 421, which
  stops DNS rebinding;
- **per-session token** - injected into the page, required on every `/api/*`
  call, so a page you visit cannot drive this one;
- **validated providers** - no non-http URLs, no embedded credentials, no
  silently re-pointing a provider that holds a key;
- **model paths** stay inside your model folders.

Details, including what is *not* protected, in [SECURITY.md](https://github.com/PredictiveManish/nayan/blob/main/SECURITY.md).

## The arithmetic it shows you

The KV cache is the number people get wrong when they plan hardware:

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
the cache grows by 56 KB every token you generate.

## What it cannot do

- **Ollama cannot show attention.** The model runs in a child process behind an
  HTTP API. Nayan reads the GGUF on disk for the exact tokenizer and exact memory
  numbers, and labels everything else unavailable rather than guessing.
- **Cloud endpoints cannot show anything internal.** Probabilities and timing are
  the honest ceiling.
- **A bare `.gguf` cannot generate.** Tokenise it, measure it and read its
  weights offline; running it needs Ollama or a llama.cpp server.
- **The logit lens is an approximation** for intermediate layers - it is what
  those activations would decode to through the model's own output path, not a
  claim about what the model "really thinks".
- **Attention is not explanation.** The peak is often the first token (an
  attention sink), which is a property of the architecture, not a statement about
  which word mattered. There is no attribution or patching yet.
- **Long prompts are truncated in the attention view** (last 256 key positions).
- **The Weights view needs a GGUF.** A Hugging Face repo keeps its weights in
  safetensors, which this does not decode yet.

## Development

```bash
pip install -e '.[deep,dev]'
pytest -q                     # 115 tests, including real-weight and deep-backend checks
pytest -q -m "not deep"       # skip the torch tests
```

```
nayan/
├── gguf.py            GGUF container, tensor table, BPE/SPM tokenizer
├── weights.py         decode real tensor values: 13 quantisation types
├── memory.py          KV cache and weight accounting
├── discovery.py       find models on disk, probe servers
├── downloads.py       Hub and Ollama pulls with progress
├── trace.py           the ledger schema every backend fills
├── backends/          transformers · ollama · gguf · cloud
├── server.py          FastAPI + SSE, with the security guard
├── cli.py             rich terminal output
└── web/               the dashboard (no build step, no CDN)
```

Tests use a real 1.1 MB llama-architecture model
([`ggml-org/models`](https://huggingface.co/ggml-org/models) `stories260K.gguf`)
so the parser is checked against genuine bytes, and a real 135M model for the
deep path. The frontend has a lint that fails the build on unescaped model text.

## License

MIT. See [LICENSE](https://github.com/PredictiveManish/nayan/blob/main/LICENSE).
