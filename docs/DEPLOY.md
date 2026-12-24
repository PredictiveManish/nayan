# Deploying nayan

There are three different things people mean by "deploy nayan". They have very
different costs, risks and audiences. Pick deliberately.

| | what it is | who uses it | effort | cost |
|---|---|---|---|---|
| **A. Hosted demo** | a public URL where anyone can look around | strangers from a launch post | hours | ~$0–5/mo |
| **B. Self-hosted gateway** | one instance per team, on their network | a customer's platform team | a day | their hardware |
| **C. Hosted collector** | traces shipped to your dashboard, multi-tenant | paying customers | weeks | real |

Most people want A on launch day and B for the first customer. C is a different
product; see the end.

---

## A. Hosted demo — a URL anyone can open

The image ships a real 1.1 MB model (293K parameters) so the container is not an
empty dashboard on first visit. Tokens, weights and memory all work. Generation
does not: a bare `.gguf` can be read and measured, not run.

```bash
docker build -t nayan .
docker run -p 8080:8080 \
  -e NAYAN_ALLOWED_HOSTS=localhost \
  -e NAYAN_READ_ONLY=1 \
  nayan
```

On Fly.io, which is the shortest path to a public URL:

```bash
fly launch --no-deploy --copy-config --name nayan-demo   # uses fly.toml
fly secrets set NAYAN_ALLOWED_HOSTS=nayan-demo.fly.dev
fly deploy
```

**`NAYAN_ALLOWED_HOSTS` is not optional.** The app refuses any Host header it
does not recognise (HTTP 421) — that is what defeats DNS rebinding, and it means
a deployed instance answers nothing until you name its hostname.

**`NAYAN_READ_ONLY=1` is not optional either.** Without it, every visitor shares
one session token served in the page, so any visitor can add endpoints, download
models or delete runs. With it, write routes answer 403; `/api/run`,
`/api/tokenize`, `/api/models/card` and `/api/weights` still work so people can
explore the model.

What a visitor can do in read-only mode: browse models, read tokenizer output,
decode weights from the file, compute memory, run a prompt through an
inspectable model. What they cannot do: change anything.

### Want real generation in the demo?

`docker build --build-arg WITH_DEEP=1` adds torch and transformers (~2.4 GB
image). Fly needs `memory = "2gb"` and the first request after a cold start
loads the model — a few seconds. Do not do this on the free tier.

---

## B. Self-hosted gateway — the thing you actually sell

A customer runs this next to their inference stack:

```bash
docker run -d --name nayan \
  -p 8765:8765 \
  -v nayan-data:/data \
  -e NAYAN_ALLOWED_HOSTS=nayan.internal.example.com \
  -e NAYAN_GATEWAY_KEY=$(openssl rand -hex 24) \
  nayan nayan watch --host 0.0.0.0 --gateway
```

Their agent points at `http://nayan.internal.example.com:8765/v1`, registers
their Ollama or vLLM endpoints in the console, sets routing rules, and every
call is recorded. Nothing leaves their network.

This is the deployment that makes the product's claim true: **the traces never
leave the building.**

---

## C. Why you cannot simply host the gateway for everyone

This is the part worth understanding before pitching.

A hosted gateway would receive an agent's request and forward it to the
customer's model. But their model is usually at `http://localhost:11434` — on
their laptop. **Your server cannot reach their localhost.** Options:

1. **They expose their Ollama publicly.** Don't recommend this. An open
   inference server is free compute for whoever finds it.
2. **They run a tunnel** (`cloudflared`, `ngrok`). Works, fragile, awkward to
   sell.
3. **You host the models.** GPU bills become yours; a 7B model is ~$0.5–1/hr on
   a rented GPU. This is a different business.
4. **They bring cloud API keys** (OpenAI, Anthropic, Together). Those endpoints
   *are* reachable from your server, so a hosted gateway works — but you are now
   storing other people's credentials and paying for their tokens.

A hosted gateway that only works for cloud APIs is a router, not an
observability tool. Which leads to the honest version of C:

**Host the traces, not the inference.** The customer runs `nayan` beside their
stack (B above); a collector forwards *traces only* to your dashboard. This is
how Langfuse and LangSmith work, and it is the only shape that supports local
inference and multi-tenancy at once.

That needs, before it is a product:

- accounts, sessions, per-tenant isolation of `runs/` and `regressions.json`
- a collector mode that ships events out (today storage is deliberately local)
- encryption at rest for anything captured, and a retention policy per tenant
- rate limits, quota, and a cost cap
- a privacy page that says exactly what is stored

Weeks, not hours. Do not fake it with one shared container.

---

## Security checklist for anything public

- `NAYAN_ALLOWED_HOSTS` names the exact hostname. Never `*`.
- `NAYAN_READ_ONLY=1` for a demo.
- No `--gateway` on a public demo: it is an open door to your model credits.
- Put it behind TLS (Fly and Render do this; a bare VPS needs Caddy or nginx).
- Registry URLs are validated against SSRF: no non-http schemes, no embedded
  credentials, no cloud metadata or link-local addresses. Loopback and private
  ranges are allowed on purpose — that is where Ollama lives — so on a public
  instance, treat "who can register an endpoint" as the real control.
- Runs live in `$NAYAN_HOME/runs`. Back that directory up or mount it; it is the
  only state worth keeping.

## What it costs

- Fly shared-cpu-1x, 512 MB, scale to zero: a demo is a few dollars a month.
- With `WITH_DEEP=1`: 2 GB RAM, no scale-to-zero, ~$10–15/mo.
- Self-hosted: a container and a volume. That is the whole bill.
