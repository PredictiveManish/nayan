# How it works

What actually happens between your prompt and the next word, and which number in
nayan shows it.

## 0. The weights, before anything runs

A model file is a header, a table of tables, then the tables. Almost every table
is quantised: a group of 32 or 256 numbers shares one or two 16-bit scale
factors, and each number is stored as a 4- or 6-bit code.

Reading one weight means three steps:

```
1. find its block         offset = data_start + row * row_stride + (col // block) * block_bytes
2. unpack the code        code = (qs[col % 32] >> (4 * half)) & 0x0F
3. apply the scale        value = d * (code - 8)          # Q4_0
```

Q4_K and Q6_K add a per-sub-block scale and a minimum, and Q3_K packs the
high bit of each weight into a separate 32-byte mask shared across 128 weights.
Every one of those layouts is implemented here and checked against the reference
implementation, so the numbers on screen are the numbers the model multiplies.

The file also tells you what it costs before you load it: the tensor table gives
the byte count of every table exactly, which is where the Memory view's weight
figure comes from.

## 1. Tokenisation

A model never sees text. It sees integers, and each integer indexes a row of the
embedding matrix.

nayan reads the vocabulary out of the model file itself — `tokenizer.ggml.tokens`
in a GGUF, or `tokenizer.json` in a Hugging Face repo — and rebuilds the exact
tokenizer, so the ids on screen are the ids the model received.

Two families ship in practice:

**Byte-level BPE** (llama-3, Qwen, DeepSeek, GPT-2). Text is split by a
pre-tokenisation regex, each piece is mapped to printable unicode bytes, then
adjacent pairs are merged by rank until no merge applies. The merge table is
`tokenizer.ggml.merges`.

**SentencePiece with score merging** (llama-2, Gemma, Phi-2). Spaces become `▁`,
the string is split into characters, and adjacent symbols are merged whenever the
concatenation exists in the vocabulary, always choosing the highest-scoring
candidate. Unknown characters fall back to `<0xNN>` byte tokens.

```bash
nayan tokenize hf:HuggingFaceTB/SmolLM2-135M-Instruct "The capital of France is"
# 5 tokens: The(504) Ġcapital(3575) Ġof(282) ĠFrance(4649) Ġis(314)
```

The `Ġ` is not decoration: it is the byte-level encoding of a leading space. It
is why `" France"` and `"France"` are different tokens.

## 2. Prefill

The whole prompt goes through the network in one pass. For each layer:

```
x = x + Attn(LayerNorm(x))       # every token looks at every earlier token
x = x + MLP(LayerNorm(x))        # each token is transformed on its own
```

Self-attention is the only place tokens mix:

```
Q = x W_q      K = x W_k      V = x W_v
scores = Q Kᵀ / sqrt(d_head) + mask     # mask keeps the future out
A = softmax(scores)
out = A V
```

`A` is the matrix nayan draws in the **Attention** view. One row per head, one
column per key position, each row summing to 1.

The **entropy** of a row, in bits, says how decided that head is: near 0 means it
looks at one token, `log2(n)` means it is spread evenly across all of them.

Prefill is compute-bound and parallel: 35 tokens take about as long as one, which
is why the first token is slow and the rest are fast.

## 3. Decode

From here on, one token per step. The new token is embedded, pushed through the
same layers, and the KV cache means the model does not recompute the past — it
appends one key and one value vector per head, per layer.

That append is the entire cost model of generation:

```
per token = 2 x layers x kv_heads x head_dim x bytes_per_element
```

A 7B model with 28 layers, 4 KV heads and 128 head-dim in fp16 costs
**56 KB per token**. At 32k tokens that is 1.79 GB, on top of the weights.

Generation ends when the model emits its end-of-sequence token, or when the
context window is full — whichever comes first. Both are recorded in the trace as
`stop_reason`. Nothing else stops it: the token count is not a budget, it is an
outcome.

This is why grouped-query attention exists: 32 KV heads instead of 4 would make
that cache eight times larger for almost no quality gain.

## 4. The decision

The final hidden state is multiplied by the unembedding matrix to produce one
logit per vocabulary entry — 49,152 numbers for the model in the screenshots.

```
probs = softmax(logits / temperature)
```

Then the filters, in the order nayan shows them:

| step | what it does | why |
|---|---|---|
| temperature | divides the logits before softmax | 0 → argmax, 1 → the model's own distribution, >1 → flatter |
| top-k | keeps the k most likely tokens | bounds the tail |
| top-p | keeps the smallest set whose probabilities sum to p | adapts to how confident the model is |
| min-p | drops anything below `min_p × max_prob` | relative floor |
| sample | draws once from what is left | the actual randomness |

nayan records the counts at each stage, the mass that survived, the entropy,
and the exact random number drawn — so a run with a fixed seed is reproducible
down to the token.

Temperature 0 is not "the model is certain": the probability of the chosen token
is still whatever it was. Greedy decoding just ignores it.

## 5. The logit lens

For every layer, nayan takes that block's output, applies the model's own
final norm and unembedding, and reads the top prediction:

```
lens(layer_i) = softmax(lm_head(final_norm(h_i)))
```

At the last layer this is algebraically identical to the model's real output, and
`tests/test_deep.py::test_logit_lens_reproduces_the_model_at_the_last_layer`
asserts it. Earlier layers are an approximation — but a revealing one: you can
watch a fact appear at layer 12, get overwritten at layer 20, and come back at
layer 27.

## 6. Memory

Four pools, and only one of them grows while you type:

| pool | size | grows with |
|---|---|---|
| weights | fixed by the file and dtype | nothing |
| KV cache | `2 × layers × kv_heads × head_dim × bytes × tokens` | every token |
| activations | scratch for one forward pass | prompt length |
| overhead | runtime, graph buffers, allocator | roughly fixed |

nayan measures the weights from live tensors in the deep backend, and computes
the cache from the architecture in every backend — then shows the formula with
your model's numbers in it, so you can check the arithmetic yourself.
