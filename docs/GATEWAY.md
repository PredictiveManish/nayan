# Gateway: routing, agents, and runs

The inspector watches one inference. The gateway watches every inference an
application makes, and decides which model serves each one.

```bash
nayan watch --gateway
```

It prints a base URL and a key:

```
  gateway open for agents
    base_url : http://127.0.0.1:8765/v1
    api_key  : nayan-...
    routing  : send X-Nayan-Task to match a rule, X-Nayan-Run to group calls
    console  : http://127.0.0.1:8765/gateway
```

## Point an agent at it

Any OpenAI-compatible client works; only the base URL and the key change.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="nayan-...")

r = client.chat.completions.create(
    model="auto",                      # or a registered alias
    messages=[{"role": "user", "content": "write a binary search in python"}],
    extra_headers={
        "X-Nayan-Task": "coding",      # what routing rules match on
        "X-Nayan-Run": "session-42",   # groups these calls into one run
    },
)
```

Streaming, tools and every other parameter pass through untouched.

## Register models

Console → **Models**, or:

```bash
curl -X POST localhost:8765/api/registry/models \
  -H "X-Nayan-Token: $TOK" -H 'Content-Type: application/json' \
  -d '{"alias":"qwen","model":"qwen3:4b","base_url":"http://localhost:11434/v1","provider":"ollama"}'
```

An entry holds no credential. It names the **environment variable** that does
(`api_key_env`), exactly as the cloud providers do, so a config file can be
shared without leaking anything.

## Routing

Rules map a task name to an alias. Lower priority number wins.

| task | model | priority |
|---|---|---|
| coding | qwen | 10 |
| summarise | llama | 20 |

Plus a **default** (no task matched) and a **fallback** (the chosen model failed
to connect — tried once, never looping back to itself).

Resolution order, first match wins:

1. the request named a registered alias → `explicit`
2. a task matched an enabled rule → `rule`
3. the default → `default`
4. otherwise the request fails with a reason

Every call records which one fired and why, in plain words:

> task 'coding' matched a rule pointing at 'qwen' (priority 10)

There is no model deciding which model to use. That is the point.

## Inspecting a run

Console → **Runs** → a run shows every call in order: the model, the routing
reason, latency, the request, the response, tool calls, usage, and any error.

Each call carries an `X-Nayan-Run` id, so an agent's whole execution groups
together even when it spans several models.

## Privacy

**Prompts are stored on disk.** If you point an agent at the gateway, every
request body it sends is written to `$NAYAN_HOME/runs` (default `~/.nayan/runs`)
so the timeline and replay have something to show. That includes whatever your
users typed. This is the one thing to decide before you run it anywhere real.

What limits the exposure:

- **`NAYAN_CAPTURE_BODIES=0`** stores only message counts, character counts and
  digests. No prompt text, no response text. Replay and investigation need the
  body, so they stop working; the timeline still shows routing, latency and
  tool requests.
- **`NAYAN_RETENTION_DAYS=7`** (the default) deletes older run files. Set it to
  `0` to keep them forever, or lower it to 1 if you are handling anything
  sensitive.
- **API keys are never written to disk.** The registry stores the name of the
  environment variable, and `Authorization`-style headers are redacted before a
  call is saved.
- **`DELETE /api/runs/<id>`** removes a run immediately.
- The gateway is off unless you pass `--gateway`, and it needs the key even on
  localhost.

## Requested, executed, observed

A tool call is three facts, and they are not interchangeable.

| state | where it comes from | what it proves |
|---|---|---|
| **requested** | the model's response (`tool_calls`) | the model asked. Nothing more. |
| **executed** | `tool_executed` (or the older `tool_result`), reported by the executor | the tool ran, and here is its result digest |
| **observed** | a `role: tool` message in the *next* request | the model was told something. Not that it is true. |

The gateway sits on the model HTTP path, so it sees **requested** and
**observed** on its own, and **executed** only when an integration reports it.

`tool_observed` is emitted automatically: when the next request contains a
`role: tool` message whose `tool_call_id` matches a pending request, nayan
records the digest, the length and a short preview. It is deliberately *not*
called executed, because the harness wrote that message and may have truncated,
summarised or rewritten the tool's output on the way.

To mark a tool executed, have the executor report it:

```bash
curl -X POST localhost:8765/api/runs/<run>/events \
  -H "X-Nayan-Token: $TOK" -H 'Content-Type: application/json' \
  -d '{"type":"tool_executed","call_id":"<model call id>","tool":"search",
       "data":{"tool_call_id":"call_abc","status":"ok","result_digest":"..."}}'
```

Capture the raw result at execution time if you can. A later request may carry
a compacted version, and a replay built from it would show a result the model
never saw in that form.

A tool with no executed report and no observed message stays `unconfirmed` and
is counted that way, because a call that never ran must not look like work that
was done.

## What this does not do

- **No SDK.** The OpenAI-compatible surface is the integration. LangChain,
  CrewAI and friends work through it; native integrations are not built.
- **No automatic task classification.** The task comes from an explicit header.
  Guessing it from the prompt would be exactly the opaque behaviour routing is
  meant to replace.
- **No attribution from a run to model internals yet.** A call captured here has
  the exact prompt, so you can re-run it in the inspector and see tokens,
  attention and the logit lens — but the two are not linked by id yet.
- **Not a proxy for production.** It is single-process, stores runs on disk, and
  is meant for a developer's machine.

## Execution events

A run is more than a list of calls. Every call also emits events, in order:

```
14:15:47.014  run_started        observed
14:15:47.014  routing_decision   observed  qwen
14:15:47.014  model_request      observed  qwen
14:15:47.014  model_call
14:15:47.087  model_response     observed  qwen
14:15:47.095  tool_result        reported  search
```

The `source` column is the honest part:

- **observed** — nayan saw it happen. A model *asking* for a tool is observed.
- **reported** — an integration told us. A tool *running* happens in the agent,
  outside the gateway, so nayan cannot see it.

Nayan never invents a tool execution it did not see. If your agent runs the tool
itself, report the result:

```bash
curl -X POST localhost:8765/api/runs/<run>/events \
  -H "X-Nayan-Token: $TOK" -H 'Content-Type: application/json' \
  -d '{"type":"tool_result","tool":"search","data":{"result":"2 hits"}}'
```

Valid types: `tool_result`, `run_completed`, `run_failed`, and anything else in
`nayan.runs.EVENT_TYPES`. Anything outside that vocabulary is rejected.

## Investigating a captured call

Every call in the console has three actions. Two of them are honest about what
they can and cannot show.

### Investigate internals

The prompt is replayed through a model nayan can open, and the result is stored
as an **investigation** attached to the call.

**Every investigation is a reproduction.** Calling the backend runs a new
inference; even with identical weights, parameters and prompt it is a different
execution from the one the gateway served. Nayan does not capture activations
during a gateway call, so it cannot show the internals of the original — and a
matching model name proves nothing about whether the execution is the same.

The record therefore always says `kind: "reproduction"`, lists the differences
it knows about (model identity, sampling parameters, backend), and the UI labels
it in capitals. The limitation is real: **original-execution inspection is not
implemented**, because nothing instruments the upstream's forward pass.

The generated trace is written through the server's normal trace storage, so the
"open the full trace" button resolves. If storage fails, the response says
`trace_stored: false` with the error, and no trace id is offered.

### Replay and compare

Sends the captured request again to the same registered endpoint and shows both
answers side by side. Identical text is expected only when sampling is
deterministic and the upstream has not changed; the comparison says so rather
than promising reproducibility the backend cannot guarantee.

### Save as a regression case

A case is **self-contained**: it stores the request (messages, parameters and
tool definitions), the expected response, and the model it was captured against.
It deliberately does not point at the run it came from, so deleting or expiring
that run does not break it.

`POST /api/regressions/<id>/run` resolves the model through the current registry,
replays the stored request, and compares:

- response text — `exact` (default), `contains`, or `ignore`
- tool calls — by function name and arguments
- finish reason

It returns `pass`, a list of `differences`, and both responses. If the model has
since been unregistered, the call fails with a message saying so rather than a
stack trace. Cases live in `~/.nayan/regressions.json` and are managed from the
**Regressions** tab.

## Streaming

A streamed response arrives in fragments, and two parts of that need care.

**Tool calls.** A streamed tool call is not one object: the id, the function name
and the JSON arguments arrive across several chunks, each carrying an `index`
that identifies which call it belongs to. Nayan accumulates per index and
concatenates the fragments, so the stored tool call has the same shape as a
non-streaming one — `{id, type, function: {name, arguments}}` — including when
several tool calls are open at once.

**Fallback.** A stream that has already sent bytes to the client cannot be
restarted, so the rules differ from the non-streaming path:

| failure | behaviour |
|---|---|
| cannot connect, or the upstream answers with an HTTP error *before* any output | the fallback model is tried once |
| the stream breaks *after* output has started | no retry — an error event is emitted and the reason recorded |

Both cases record which model actually served the response (`served_by`), keep
the original routing decision untouched, and emit a `fallback_used` event. The
`X-Nayan-Model` response header names the serving model, and `X-Nayan-Fallback`
names the one that failed.

## Fallback is loud

A silent fallback is the dangerous kind: the run looks fine and the answer came
from a model the rules did not choose. The run summary records:

- `fallback_calls` and `fallback_seconds` (first fallback call to the end of the
  run, or to the last fallback call if the run recovered)
- `on_fallback`, true when the run was still on the fallback model when it ended
- `fallback_models` and `fallback_intended`, the model that answered and the one
  the rule asked for

The console shows a banner at the top of the run:

> Fallback used. 2 of 2 calls were answered by `backup` instead of `primary`.
> The agent was still on it when the run ended. Time on the wrong model: 3s.

## Run lifecycle

The gateway emits `run_started`, `routing_decision`, `model_request`,
`model_response`, `tool_requested` and `fallback_used`. It does **not** decide
that a run has finished: one model response is not the end of an agent's work.

Terminal events are reported by the integration:

```bash
curl -X POST localhost:8765/api/runs/<run>/events \
  -H "X-Nayan-Token: $TOK" -H 'Content-Type: application/json' \
  -d '{"type":"run_completed"}'
```

A run has exactly one terminal event. A second `run_completed` or `run_failed`
returns 409 and is not stored, so the end of a run cannot be quietly rewritten.

## Trust model

The registry makes outbound requests, so a base URL is an SSRF surface. Nayan
refuses:

- any scheme other than `http`/`https`
- credentials embedded in the URL
- cloud metadata addresses (`169.254.169.254`, `metadata.google.internal`,
  `instance-data`) and `0.0.0.0`
- link-local, multicast and reserved address space

Loopback and private ranges stay allowed, because that is where Ollama, vLLM and
llama.cpp run. A hostname is resolved and checked when it is registered; a name
that later resolves somewhere else (DNS rebinding) is not covered. The trust
model is: register endpoints you control.

## What this still does not do

- **No tool execution.** The gateway forwards tool *requests*; running them is
  the agent's job.
- **No original-execution internals.** Every investigation is a reproduction;
  nothing instruments the upstream's forward pass.
- **No automatic linkage from a call to an existing trace.** An investigation
  creates its own trace and records the id on the event; there is no merge with
  a trace you already have open.
- **No activation patching, attribution, SAEs or circuit discovery.** Those need
  GPU-scale validation; shipping them half-tested would be the fake-data failure
  this project avoids.
