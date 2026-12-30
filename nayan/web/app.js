/* nayan dashboard - no framework, no build step, no network.
   Every number on screen comes from the local API. */

const state = {
  models: [],
  servers: [],
  model: null,        // selected model id
  card: null,         // model card / describe payload
  trace: null,        // last completed trace
  live: null,         // trace being built during a stream
  tab: "live",
  selLayer: 0,
  step: 0,
  attnScale: "head",
  tokMode: "mine",
  afterRunTab: null,
  onboarded: false,
  deepAvailable: true,
  running: false,
  abort: null,
};

const $ = (sel, root = document) => root.querySelector(sel);
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined && text !== null) n.textContent = text;
  return n;
};
const fmtBytes = (n) => {
  if (n === null || n === undefined) return "n/a";
  if (typeof n === "string") return n;
  const u = ["B", "KB", "MB", "GB", "TB"];
  let i = 0, v = n;
  while (Math.abs(v) >= 1024 && i < u.length - 1) { v /= 1024; i++; }
  return (i < 2 ? v.toFixed(0) : v.toFixed(2)) + " " + u[i];
};
const fmtCount = (n) => {
  if (n === null || n === undefined) return "?";
  if (n >= 1e9) return (n / 1e9).toFixed(2) + "B";
  if (n >= 1e6) return (n / 1e6).toFixed(2) + "M";
  if (n >= 1e3) return (n / 1e3).toFixed(1) + "K";
  return String(n);
};
const fmtPct = (p) => (p === null || p === undefined) ? "-" : (p * 100).toFixed(1) + "%";
// Every model-derived string that reaches innerHTML goes through this.
// Quotes are escaped too, so it is safe inside an attribute as well as in text.
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, c => (
  { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function toast(msg, ms = 5200) {
  const t = el("div", "toast", msg);
  document.body.appendChild(t);
  setTimeout(() => t.remove(), ms);
}

function authHeaders(extra) {
  const meta = document.querySelector('meta[name="nayan-token"]');
  const token = meta ? meta.getAttribute("content") : "";
  return Object.assign({}, extra || {}, token ? { "X-Nayan-Token": token } : {});
}

async function api(path, opts = {}) {
  opts = Object.assign({}, opts, { headers: authHeaders(opts.headers) });
  const res = await fetch(path, opts);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch (e) {}
    throw new Error(detail);
  }
  return res.json();
}

/* ------------------------------------------------------------------ boot */
async function boot() {
  let ver = "?";
  try {
    const health = await api("/api/health");
    ver = health.version;
    $("#version").textContent = "v" + ver;
    if (health.deep_available !== undefined) state.deepAvailable = !!health.deep_available;
  } catch (e) { /* server may be older */ }
  window.__VERSION__ = ver;
  $("#stamp").textContent = "nayan " + ver + " · built " +
    new Date().toISOString().slice(0, 16).replace("T", " ");
  await loadModels();
  renderEmptyState();
  wire();
}

async function loadModels() {
  $("#model-count").textContent = "scanning…";
  try {
    const data = await api("/api/models");
    state.models = data.models || [];
    state.servers = data.servers || [];
    renderSidebar(data);
  } catch (e) {
    toast("scan failed: " + e.message);
    $("#model-count").textContent = "";
  }
}

function renderSidebar(data) {
  const list = $("#model-list");
  list.innerHTML = "";
  $("#model-count").textContent = state.models.length ? state.models.length + " found" : "none";

  if (!state.models.length) {
    const p = el("div", "note");
    p.textContent = "No models found yet. Download the starter model or open Get a model.";
    list.appendChild(p);
    $("#empty-state").hidden = false;
    $("#work").hidden = true;
    renderEmptyState();
  }

  const groups = {
    hf: state.deepAvailable ? "Deep view available" : "Hugging Face (needs nayan[deep])",
    ollama: "Ollama",
    gguf: "GGUF files",
  };
  for (const key of ["hf", "ollama", "gguf"]) {
    const items = state.models.filter(m => m.source === key);
    if (!items.length) continue;
    const h = el("div", "side-head", groups[key]);
    h.style.paddingTop = "10px";
    list.appendChild(h);
    for (const m of items) list.appendChild(modelItem(m));
  }

  const sel = $("#model-select");
  sel.innerHTML = "";
  if (!state.model && state.models.length) {
    const preferred = state.models.find(m => m.deep) || state.models[0];
    setTimeout(() => selectModel(preferred.id), 0);
  }
  if (!state.models.length) {
    sel.appendChild(new Option("no models", ""));
  }
  for (const m of state.models) {
    const lens = m.deep ? "deep" : (m.backends.includes("ollama") ? "ollama" : "file");
    sel.appendChild(new Option(m.name + "  ·  " + lens + "  ·  " + m.size_human, m.id));
  }
  if (state.model) sel.value = state.model;

  const srv = $("#server-list");
  srv.innerHTML = "";
  for (const s of state.servers) {
    const d = el("div", "srv");
    d.innerHTML = '<span class="dot"></span>' + esc(s.kind) + " · " + esc(s.url);
    srv.appendChild(d);
  }
}

function modelItem(m) {
  const item = el("div", "model-item");
  if (m.id === state.model) item.classList.add("active");
  const lens = m.deep ? ["deep", "pill-deep"] : (m.backends.includes("ollama") ? ["ollama", "pill-local"] : ["file", "pill-file"]);
  item.innerHTML =
    '<div class="mi-name" title="' + esc(m.id) + '">' + esc(m.name) + "</div>" +
    '<div class="mi-meta"><span>' + esc(m.architecture || "?") + "</span>" +
    "<span>" + esc(m.params_human) + "</span><span>" + esc(m.size_human) + "</span>" +
    '<span class="pill ' + lens[1] + '">' + lens[0] + "</span></div>";
  item.onclick = () => selectModel(m.id);
  return item;
}

/* ------------------------------------------------------------- selection */
async function selectModel(id) {
  if (!id) return;
  liveStop();
  A.i = 0;
  state.model = id;
  state.trace = null;
  state.live = null;
  state.mineTokens = null;
  state.mineText = null;
  state.lastError = null;
  state.step = 0;
  state.selLayer = 0;
  W.map = null; W.tensor = null; W.data = null; W.err = null;
  W.token = null; W.tokenData = null; W.block = 0; W.loading = false;
  G.options = []; G.answered = false; G.picked = null;
  document.querySelectorAll(".model-item").forEach(n => n.classList.remove("active"));
  document.querySelectorAll(".model-item").forEach(n => {
    const name = n.querySelector(".mi-name");
    if (name && name.title === id) n.classList.add("active");
  });
  $("#model-select").value = id;
  $("#empty-state").hidden = true;
  $("#work").hidden = false;

  const m = state.models.find(x => x.id === id);
  const lens = m && m.deep ? ["deep view", "badge-deep"]
    : (id.startsWith("cloud:") ? ["cloud · probabilities only", "badge-cloud"]
      : (id.startsWith("gguf:") ? ["file · weights + tokens, no run", "badge-local"]
        : ["ollama · no layer internals", "badge-local"]));
  const badge = $("#lens-badge");
  badge.className = "badge " + lens[1];
  badge.textContent = lens[0];

  const runbar = document.querySelector(".runbar");
  if (runbar) runbar.classList.toggle("no-run", id.startsWith("gguf:"));

  renderStrip(m);
  renderView();
  try {
    state.card = await api("/api/models/card?model=" + encodeURIComponent(id));
    renderStrip(m);
    if (state.tab === "overview" || state.tab === "memory") renderView();
  } catch (e) {
    state.card = { error: e.message };
  }
}

function renderStrip(m) {
  const strip = $("#card-strip");
  strip.innerHTML = "";
  if (!m) return;
  const c = (state.card && state.card.card) || {};
  const arch = c.architecture || m.architecture || "?";
  const layers = c.n_layers ?? m.n_layers ?? "?";
  const vocab = (c.vocab_size ?? m.vocab_size);

  // one readable line; the full table is one click away, not in your face
  const line = el("div", "strip-line");
  line.innerHTML = "<b>" + esc(m.name) + "</b>" +
    "<span class='strip-meta'>" + esc(arch) + " · " + esc(String(layers)) + " layers · " +
    esc(m.params_human || "?") + " params · " + esc(fmtBytes(m.size_bytes)) + "</span>";
  const toggle = el("button", "btn btn-ghost btn-sm", "details");
  line.appendChild(toggle);
  strip.appendChild(line);

  const grid = el("div", "strip-grid");
  grid.hidden = true;
  const items = [
    ["heads", (c.n_heads ?? m.n_heads ?? "?") + (c.n_kv_heads && c.n_kv_heads !== c.n_heads ? " (" + c.n_kv_heads + " kv)" : "")],
    ["hidden", c.hidden_size ?? m.hidden_size ?? "?"],
    ["vocab", vocab ? Number(vocab).toLocaleString() : "?"],
    ["context", (c.context_length ?? m.context_length) ? Number(c.context_length ?? m.context_length).toLocaleString() : "?"],
    ["quant", c.quant_mix ? Object.keys(c.quant_mix).slice(0, 2).join(" ") : (c.dtype || m.quant || "-")],
    ["backend", m.kind || m.backend || "?"],
  ];
  for (const [k, v] of items) {
    const d = el("div", "kv");
    d.appendChild(el("span", "k", k));
    d.appendChild(el("span", "v", String(v)));
    grid.appendChild(d);
  }
  toggle.onclick = () => { grid.hidden = !grid.hidden; toggle.textContent = grid.hidden ? "details" : "hide"; };
  strip.appendChild(grid);
}

/* ------------------------------------------------------------------ run */
async function runPrompt() {
  if (state.running) return;
  const prompt = $("#prompt").value.trim();
  if (!prompt) { toast("type a prompt first"); return; }
  const tokCap = parseInt($("#p-tokens").value, 10);
  const params = {
    // blank defaults to 128 tokens so base models don't loop across the whole context;
    // enter 0 explicitly to run until EOS or context limit
    max_new_tokens: isNaN(tokCap) ? 128 : tokCap,
    temperature: +$("#p-temp").value || 0,
    top_p: +$("#p-topp").value || 1,
    raw_prompt: $("#p-raw").checked,
  };
  const seed = $("#p-seed").value;
  if (seed !== "") params.seed = +seed;

  state.running = true;
  state.lastError = null;
  state.live = { tokens: [], steps: [], prefill: {}, capabilities: {}, model_name: state.model, notes: [], _t0: performance.now() };
  $("#btn-run").disabled = true;
  $("#btn-stop").hidden = false;
  setTab(state.tab);

  const ctrl = new AbortController();
  state.abort = ctrl;
  try {
    const res = await fetch("/api/run/stream", {
      method: "POST",
      headers: authHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ model: state.model, prompt, params }),
      signal: ctrl.signal,
    });
    if (!res.ok) {
      let d = res.statusText;
      try { d = (await res.json()).detail || d; } catch (e) {}
      throw new Error(d);
    }
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n\n")) >= 0) {
        const chunk = buf.slice(0, idx);
        buf = buf.slice(idx + 2);
        if (!chunk.startsWith("data: ")) continue;
        let ev;
        try { ev = JSON.parse(chunk.slice(6)); } catch (e) { continue; }
        handleEvent(ev);
      }
    }
  } catch (e) {
    if (e.name === "AbortError") {
      if (state.live && state.live.steps.length) {
        const decodeMs = state.live.steps.slice(1).reduce((a, s) => a + (s.duration_ms || 0), 0);
        const prefillMs = (state.live.prefill && state.live.prefill.duration_ms) || 0;
        const totalMs = Math.max(prefillMs + decodeMs, performance.now() - (state.live._t0 || performance.now()));
        state.live.timing = {
          stop_reason: "cancelled",
          prefill_ms: prefillMs,
          decode_ms: decodeMs,
          total_ms: totalMs,
          decode_steps: state.live.steps.length,
          decode_tokens_per_sec: decodeMs > 0 && state.live.steps.length > 1
            ? (state.live.steps.length - 1) / (decodeMs / 1000)
            : null,
        };
        state.trace = state.live;
        state.live = null;
        renderView();
        toast("stopped · " + state.trace.steps.length + " steps kept");
      }
    } else {
      state.lastError = e.message;
      toast(e.message, 12000);
    }
  } finally {
    state.running = false;
    state.abort = null;
    $("#btn-run").disabled = false;
    $("#btn-stop").hidden = true;
  }
}

function handleEvent(ev) {
  if (ev.kind === "tokenized") {
    state.live.tokens = ev.tokens || [];
    if (ev.rendered) state.live.rendered_prompt = ev.rendered;
    if (state.tab === "tokens") renderView();
  } else if (ev.kind === "prefill") {
    if (state.live) state.live.prefill = ev.prefill || {};
    if (state.tab === "live") renderView();
  } else if (ev.kind === "step") {
    state.live.steps.push(ev);
    if (ev.chosen) state.live.tokens.push(ev.chosen);
    if (state.tab === "decision" || state.tab === "live") renderView();
  } else if (ev.kind === "trace") {
    state.trace = ev.trace;
    state.live = null;
    liveStop();
    A.i = 0;
    G.options = []; G.answered = false;
    if (state.afterRunTab) {
      const t = state.afterRunTab;
      state.afterRunTab = null;
      setTab(t);
    } else {
      renderView();
    }
    toast("run complete · " + (ev.trace.steps || []).length + " steps recorded");
  } else if (ev.kind === "error") {
    state.lastError = ev.message;
    toast(ev.message, 12000);
  }
}

/* ----------------------------------------------------------------- views */
const TABS = ["live", "overview", "tokens", "attention", "layers", "weights", "decision", "memory", "ledger"];

//: the bar has five tabs; every view still exists, grouped underneath
const TAB_GROUPS = {
  live:     { group: "live",     subs: [["live", "Live"], ["overview", "Model"]] },
  overview: { group: "live",     subs: [["live", "Live"], ["overview", "Model"]] },
  tokens:   { group: "tokens",   subs: [["tokens", "Tokens"], ["attention", "Attention"], ["layers", "Layers"]] },
  attention:{ group: "tokens",   subs: [["tokens", "Tokens"], ["attention", "Attention"], ["layers", "Layers"]] },
  layers:   { group: "tokens",   subs: [["tokens", "Tokens"], ["attention", "Attention"], ["layers", "Layers"]] },
  weights:  { group: "weights",  subs: [] },
  memory:   { group: "memory",   subs: [["memory", "Memory"], ["ledger", "Ledger"]] },
  ledger:   { group: "memory",   subs: [["memory", "Memory"], ["ledger", "Ledger"]] },
  decision: { group: "decision", subs: [] },
};

function paintNav(tab) {
  const spec = TAB_GROUPS[tab] || TAB_GROUPS.live;
  document.querySelectorAll("#tabs .tab").forEach(b =>
    b.classList.toggle("active", b.dataset.tab === spec.group));
  const sub = $("#subtabs");
  sub.innerHTML = "";
  if (!spec.subs.length) { sub.hidden = true; return; }
  sub.hidden = false;
  for (const [name, label] of spec.subs) {
    const b = el("button", "subtab" + (name === tab ? " active" : ""), label);
    b.onclick = () => setTab(name);
    sub.appendChild(b);
  }
}

function setTab(tab) {
  if (tab !== "live") liveStop();
  state.tab = tab;
  paintNav(tab);
  renderView();
}

function current() {
  return state.trace || state.live;
}

function renderView() {
  const view = $("#view");
  view.innerHTML = "";
  const tr = current();
  switch (state.tab) {
    case "live": return viewLive(view, tr);
    case "overview": return viewOverview(view, tr);
    case "tokens": return viewTokens(view, tr);
    case "attention": return viewAttention(view, tr);
    case "layers": return viewLayers(view, tr);
    case "weights": return viewWeights(view);
    case "decision": return viewDecision(view, tr);
    case "memory": return viewMemory(view, tr);
    case "ledger": return viewLedger(view, tr);
  }
}

function needTrace(view, what) {
  const p = el("div", "panel");
  p.innerHTML = "<h3>" + esc(what) + "</h3><div class='note'>Run a prompt first - this view is built from a real inference pass.</div>";
  view.appendChild(p);
}

/* ---- overview ---- */
function viewOverview(view, tr) {
  const card = (state.card && state.card.card) || {};
  const caps = (tr && tr.capabilities) || card.capabilities || {};
  const wrap = el("div", "grid2");

  // architecture panel
  const arch = el("div", "panel");
  arch.innerHTML = "<h3>What this model is</h3>";
  const rows = [
    ["architecture", card.architecture || "-"],
    ["layers", card.n_layers ?? "-"],
    ["hidden size", card.hidden_size ?? "-"],
    ["attention heads", card.n_heads ?? "-"],
    ["kv heads", card.n_kv_heads ?? "-"],
    ["head dim", card.head_dim ?? "-"],
    ["feed-forward", card.ffn_size ?? "-"],
    ["vocab", card.vocab_size ? card.vocab_size.toLocaleString() : "-"],
    ["context", card.context_length ? card.context_length.toLocaleString() + " tokens" : "-"],
    ["parameters", card.params ? (card.params / 1e9).toFixed(2) + "B" : "-"],
    ["bits / weight", card.bits_per_weight ?? "-"],
  ];
  const t = el("table", "data");
  for (const [k, v] of rows) {
    const r = el("tr");
    r.appendChild(el("td", "", k));
    r.appendChild(el("td", "num", String(v)));
    t.appendChild(r);
  }
  arch.appendChild(t);
  wrap.appendChild(arch);

  // capability panel
  const cap = el("div", "panel");
  cap.innerHTML = "<h3>What this lens can see <span class='sub'>the honest limits</span></h3>";
  const ct = el("table", "data");
  const capRows = [
    ["token ids", caps.tokenizer],
    ["logits", caps.logprobs],
    ["attention", caps.attention],
    ["residual stream", caps.hidden_states],
    ["logit lens", caps.logit_lens],
    ["kv cache", caps.kv_tensors ? "measured" : (caps.kv_estimate ? "computed" : false)],
    ["prefill / decode split", caps.timings],
  ];
  for (const [k, v] of capRows) {
    const r = el("tr");
    r.appendChild(el("td", "", k));
    const yes = v === true || v === "exact" || v === "full" || v === "measured";
    const td = el("td", "num", v === true ? "yes" : v === false ? "no" : String(v ?? "no"));
    td.style.color = yes ? "var(--green)" : (v === false ? "var(--red)" : "var(--amber)");
    r.appendChild(td);
    ct.appendChild(r);
  }
  cap.appendChild(ct);
  cap.appendChild(el("div", "note", "Ollama and cloud endpoints do not expose weights, so attention and the logit lens are unavailable there. Open the same model with the transformers backend for the full view."));
  wrap.appendChild(cap);
  view.appendChild(wrap);

  // last run summary
  if (tr && tr.steps && tr.steps.length) {
    const p = el("div", "panel");
    p.style.marginTop = "14px";
    p.innerHTML = "<h3>Last run</h3>";
    const out = el("div", "formula");
    out.style.whiteSpace = "pre-wrap";
    out.textContent = (tr.output_text || "").slice(0, 600) || "(no text)";
    p.appendChild(out);
    const meta = el("div", "note");
    const pre = (tr.prefill && tr.prefill.duration_ms) ? tr.prefill.duration_ms.toFixed(0) + " ms prefill" : "prefill n/a";
    meta.textContent = tr.steps.length + " generated tokens · " + pre +
      (tr.timing && tr.timing.decode_tokens_per_sec ? " · " + tr.timing.decode_tokens_per_sec + " tok/s decode" : "");
    p.appendChild(meta);
    view.appendChild(p);
  }
}

/* ---- getting unstuck: every empty state offers a way forward ---- */
const DEEP_TWINS = [
  { id: "hf:HuggingFaceTB/SmolLM2-135M-Instruct", size: "257 MB", why: "tiny, runs on CPU, all 30 layers visible" },
  { id: "hf:Qwen/Qwen3-0.6B", size: "1.2 GB", why: "same family as qwen3, grouped-query attention" },
  { id: "hf:google/gemma-3-270m-it", size: "540 MB", why: "smallest modern model with a chat template" },
];

function modelMeta(id) { return state.models.find(x => x.id === id) || null; }
function canRun() { return !!state.model && !state.model.startsWith("gguf:"); }
function isDeepModel() { const m = modelMeta(state.model); return !!(m && m.deep); }

function emptyPanel(view, title, why, opts) {
  opts = opts || {};
  const p = el("div", "panel empty-panel");
  p.appendChild(el("h3", "", title));
  p.appendChild(el("div", "note", why));

  // 1. can we just run something? offer it right here
  if (opts.offerRun && canRun()) {
    const row = el("div", "empty-actions");
    const b = el("button", "btn btn-primary", "Run a prompt now");
    b.onclick = () => runFromHere();
    row.appendChild(b);
    const hint = el("span", "dim", "uses the prompt in the box above");
    row.appendChild(hint);
    p.appendChild(row);
  }

  // 2. the model cannot generate at all
  if (opts.offerRun && !canRun()) {
    const row = el("div", "empty-actions");
    const cmd = el("code", "cmd", "ollama create mymodel -f Modelfile");
    row.appendChild(cmd);
    p.appendChild(row);
    p.appendChild(el("div", "note",
      "A bare .gguf can be tokenised, measured and read, but not run. Serve it with Ollama or " +
      "llama.cpp, then pick it as ollama:<name>."));
  }

  // a failed run is the most common reason a panel looks empty
  if (state.lastError) {
    const err = el("div", "errbox");
    err.innerHTML = "<b>The last run failed.</b> " + esc(state.lastError);
    p.appendChild(err);
  }

  // 3. this tab needs layers the current lens cannot see
  if (opts.needDeep && !isDeepModel()) {
    if (!state.deepAvailable) {
      p.appendChild(el("div", "note",
        "PyTorch is not installed in this environment. Install it with `pip install \"nayan[deep]\"` " +
        "to inspect per-head attention and the logit lens."));
    }
    p.appendChild(el("div", "note",
      "Attention, the residual stream and the logit lens live inside the model's own tensors. " +
      "Ollama runs the model in another process and only hands back text, so those numbers do " +
      "not exist on this side of the API. A model loaded from its weights does show them."));
    const box = el("div", "twins");
    box.appendChild(el("div", "twins-h", "open a model with its weights"));
    for (const t of DEEP_TWINS) {
      const row = el("div", "twin");
      row.innerHTML = "<b>" + esc(t.id.replace("hf:", "")) + "</b>" +
        "<span>" + esc(t.size) + " · " + esc(t.why) + "</span>";
      const b = el("button", "btn btn-sm", "Download & open");
      b.onclick = () => downloadTwin(t.id, b);
      row.appendChild(b);
      box.appendChild(row);
    }
    p.appendChild(box);
  }
  view.appendChild(p);
}

async function retokenizeYourText() {
  const text = $("#prompt").value || "";
  if (!text || !state.model) { renderView(); return; }
  try {
    const data = await api("/api/tokenize", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: state.model, text }),
    });
    state.mineTokens = data.tokens;
    renderView();
  } catch (e) { toast(e.message); }
}

async function runFromHere() {
  if (!canRun()) return;
  if (!$("#prompt").value.trim()) $("#prompt").value = "The capital of France is";
  await runPrompt();
}

async function downloadTwin(id, btn) {
  btn.disabled = true;
  btn.textContent = "downloading…";
  try {
    const job = await api("/api/downloads/hf", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ repo: id.replace("hf:", ""), gguf_only: false }),
    });
    const tick = async () => {
      const list = await api("/api/downloads");
      const j = (list.jobs || []).find(x => x.id === job.id);
      if (!j) return;
      if (j.status === "running" || j.status === "queued") {
        btn.textContent = j.pct ? j.pct.toFixed(0) + "%" : "downloading…";
        setTimeout(tick, 1200);
      } else if (j.status === "done") {
        btn.textContent = "opening…";
        await loadModels();
        await selectModel(id);
        toast("downloaded - open the Layers tab");
      } else {
        btn.disabled = false;
        btn.textContent = "Download & open";
        toast(j.message || "download failed", 9000);
      }
    };
    setTimeout(tick, 900);
  } catch (e) {
    btn.disabled = false;
    btn.textContent = "Download & open";
    toast(e.message, 9000);
  }
}

/* ---- glossary: plain words for the machinery ---- */
const GLOSSARY = [
  ["token", "A chunk of text the model treats as one unit - a word, part of a word, or a single character. 'France' is one token; 'unbelievable' might be three."],
  ["tokenizer", "The rulebook that cuts text into tokens and gives each one an id. It is fixed before training and never changes."],
  ["embedding", "The row of numbers a token becomes on the way in. 'cat' might be 576 numbers. Similar meanings end up with similar numbers."],
  ["unembedding / lm_head", "The last table. It scores every token in the vocabulary against the model's final state - one number per possible next token."],
  ["logit", "A raw score, before probabilities. Bigger means more likely, but they are not percentages until softmax runs."],
  ["softmax", "Turns a list of scores into probabilities that sum to 100%. It exaggerates differences: a slightly bigger score becomes a much bigger share."],
  ["temperature", "How much the model is allowed to gamble. 0 = always pick the top token. 1 = its natural distribution. 2 = chaotic."],
  ["top-k", "Keep only the k most likely tokens, throw the rest away, then renormalise. A hard cut."],
  ["top-p (nucleus)", "Keep the smallest set of tokens whose probabilities add up to p. Adapts to how confident the model is."],
  ["attention", "How each token looks back at earlier tokens and decides which ones matter. Every head keeps a weight for every earlier position."],
  ["attention head", "One independent way of looking. A model runs several in parallel per layer - 9 heads means 9 different views of the same sentence."],
  ["layer / block", "One repeating unit of the network: attention, then a small feed-forward network. Stack 30 of them and you have a 30-layer model."],
  ["residual stream", "The running total that flows through the layers. Each block reads it, changes it a little, and adds the change back."],
  ["logit lens", "A trick: take a middle layer's output and push it through the model's own last table, to see what it would have said at that point."],
  ["prefill", "The first pass, over your whole prompt at once. Parallel and fast."],
  ["decode", "Every token after that, one at a time. Slower, because each step waits for the last."],
  ["KV cache", "What the model remembers about the past so it does not recompute it. It grows with every token: that is why long chats get slower."],
  ["context window", "The maximum number of tokens the model can hold at once. Past it, there is no position left to put a token in."],
  ["quantisation", "Storing weights as 4-bit codes instead of 16-bit numbers, to make the file smaller. Cheaper, slightly less exact."],
  ["entropy", "How undecided the model is, in bits. 0 means certain; 5 bits means it is torn between many options."],
  ["greedy", "Always take the single most likely token. Deterministic - the same prompt always gives the same answer."],
  ["seed", "A number that makes the randomness repeatable. Same seed, same prompt, same output."],
];

function renderGlossary(filter) {
  const box = document.getElementById("glossary-list");
  if (!box) return;
  box.innerHTML = "";
  const q = (filter || "").toLowerCase();
  const rows = GLOSSARY.filter(([t, d]) => !q || t.includes(q) || d.toLowerCase().includes(q));
  if (!rows.length) { box.innerHTML = "<div class='hint'>nothing matches</div>"; return; }
  for (const [term, def] of rows) {
    const d = el("div", "gitem");
    d.appendChild(el("div", "gterm", term));
    d.appendChild(el("div", "gdef", def));
    box.appendChild(d);
  }
}

function renderEmptyState() {
  const box = $("#empty-state");
  if (!box || state.models.length) return;
  box.innerHTML = "";
  if (!state.onboarded) {
    box.appendChild(onboardingCard());
    return;
  }
  const p = el("div", "panel empty-panel");
  p.appendChild(el("h3", "", "No models found on this machine"));
  p.appendChild(el("div", "note",
    "Download the 257 MB starter model, search Hugging Face / Ollama, or rescan after adding a GGUF file."));
  const row = el("div", "empty-actions");
  const dl = el("button", "btn btn-primary btn-sm", "Download starter model (257 MB)");
  dl.onclick = () => downloadTwin("hf:HuggingFaceTB/SmolLM2-135M-Instruct", dl);
  row.appendChild(dl);
  const open = el("button", "btn btn-sm", "Search Hub / Pull Ollama");
  open.onclick = () => { $("#drawer").hidden = false; };
  row.appendChild(open);
  const rescan = el("button", "btn btn-ghost btn-sm", "Rescan");
  rescan.onclick = () => loadModels().then(() => toast("scan complete"));
  row.appendChild(rescan);
  p.appendChild(row);
  box.appendChild(p);
}

function onboardingCard() {
  const p = el("div", "panel onboard");
  p.innerHTML =
    "<div class='onboard-lead'>" +
      "<b>Start here</b>" +
      "<span>Pick a model, run a prompt, then look inside. Nothing leaves this machine.</span>" +
    "</div>" +
    "<ol class='onboard-steps'>" +
      "<li><b>Model</b>" +
        (state.model ? "<code>" + esc((state.model || "").split("/").pop()) + "</code>"
                     : "<span class='dim'>none yet — the 257 MB starter runs on CPU</span>") + "</li>" +
      "<li><b>Prompt</b><span class='dim'>the box below — try \u201cThe capital of France is\u201d</span></li>" +
      "<li><b>Look</b><span class='dim'>Watch · Inside · Weights · Cost · Choice</span></li>" +
    "</ol>";

  const acts = el("div", "onboard-actions");
  if (!state.model) {
    const b = el("button", "btn btn-primary btn-sm", "Download the 257 MB starter");
    b.onclick = () => downloadTwin("hf:HuggingFaceTB/SmolLM2-135M-Instruct", b);
    acts.appendChild(b);
    const more = el("button", "btn btn-sm", "Search Hub / Ollama");
    more.onclick = () => { $("#drawer").hidden = false; };
    acts.appendChild(more);
  }
  const go = el("button", "btn btn-sm", "Run the example prompt");
  go.onclick = () => {
    if (!state.model) { toast("pick a model first"); return; }
    if (!canRun()) { toast("a bare .gguf cannot generate — switch to an Ollama or HF model"); return; }
    $("#prompt").value = "The capital of France is";
    $("#p-tokens").value = "";
    $("#p-temp").value = "0";
    runFromHere();
  };
  acts.appendChild(go);
  const hide = el("button", "btn btn-ghost btn-sm", "hide");
  hide.onclick = () => { state.onboarded = true; try { localStorage.setItem("nayan-onboarded", "1"); } catch (e) {} renderView(); };
  acts.appendChild(hide);
  p.appendChild(acts);

  if (!state.deepAvailable && !state.model) {
    p.appendChild(el("div", "note",
      "Running Hugging Face weights needs PyTorch: pip install \"nayan[deep]\". " +
      "Without it, Ollama or a .gguf still gives you tokens, memory and weights."));
  }
  return p;
}

//: the six experiments, as chips instead of a wall of cards
function tryChips() {
  const p = el("div", "panel chips-panel");
  p.innerHTML = "<h3>Try one <span class='sub'>fills the prompt and runs it</span></h3>";
  const row = el("div", "chips");
  for (const x of EXPERIMENTS) {
    const b = el("button", "chip", x.title);
    b.title = x.what;
    b.onclick = () => runExperiment(x);
    row.appendChild(b);
  }
  p.appendChild(row);
  return p;
}

function experimentsPanel() {
  const p = el("div", "panel");
  p.style.marginTop = "14px";
  p.innerHTML = "<h3>Things to try <span class='sub'>each one fills in the prompt and runs it</span></h3>";
  const grid = el("div", "expgrid");
  for (const x of EXPERIMENTS) grid.appendChild(experimentCard(x));
  p.appendChild(grid);
  return p;
}

/* ---- experiments: things to try when you have no idea where to start ---- */
const EXPERIMENTS = [
  { id: "form", title: "Watch a word form",
    what: "Greedy decoding. See where in the network the answer appears.",
    prompt: "The capital of France is", temp: 0, tokens: "", tab: "layers" },
  { id: "random", title: "Feel the randomness",
    what: "Temperature 1.2. Run it twice - the answer changes.",
    prompt: "Write the first line of a story about a robot.", temp: 1.2, tokens: "", tab: "decision" },
  { id: "babble", title: "Make it babble",
    what: "Temperature 2. Every step becomes a gamble.",
    prompt: "The ocean is", temp: 2.0, tokens: "20", tab: "live" },
  { id: "certain", title: "Make it certain",
    what: "Temperature 0.1. Almost always the same token.",
    prompt: "The ocean is", temp: 0.1, tokens: "", tab: "live" },
  { id: "nonsense", title: "Confuse it",
    what: "Nonsense input still produces a confident next token.",
    prompt: "flurbo ganting zib zib the", temp: 0, tokens: "12", tab: "tokens" },
  { id: "memory", title: "Watch memory grow",
    what: "A longer answer, then look at what the KV cache costs.",
    prompt: "Tell me a short story about a girl named Lily.", temp: 0.7, tokens: "", tab: "memory" },
];

function experimentCard(x) {
  const c = el("div", "expcard");
  c.innerHTML = "<b>" + esc(x.title) + "</b><span>" + esc(x.what) + "</span>";
  const b = el("button", "btn btn-sm", "Try it");
  b.onclick = () => runExperiment(x);
  c.appendChild(b);
  return c;
}

async function runExperiment(x) {
  $("#prompt").value = x.prompt;
  $("#p-tokens").value = x.tokens;
  $("#p-temp").value = String(x.temp);
  if (!canRun()) { toast("pick a model first - the list is on the left"); return; }
  state.afterRunTab = x.tab;
  await runPrompt();
}

/* ---- guess the next token: the model is a next-token predictor, so play it ---- */
const G = { step: 0, options: [], answered: false, picked: null, right: 0, total: 0 };

function startGuess(stepIndex, steps) {
  const s = steps[Math.min(stepIndex, steps.length - 1)];
  const cands = (s.candidates || []).slice(0, 5);
  if (cands.length < 2) return;
  G.step = Math.min(stepIndex, steps.length - 1);
  G.options = cands.map(c => ({ text: c.text, prob: c.prob, chosen: c.chosen }))
    .sort(() => Math.random() - 0.5);
  G.answered = false;
  G.picked = null;
  renderView();
}

function answerGuess(i) {
  if (G.answered) return;
  G.answered = true;
  G.picked = i;
  const right = G.options[i].chosen;
  G.total += 1;
  if (right) G.right += 1;
  renderView();
}

/* ---- live: the five boxes, one token at a time ---- */
const A = { i: 0, timer: null, playing: false, speed: 1400, sweep: 0 };

function liveSteps() {
  const tr = current();
  return (tr && tr.steps) ? tr.steps : [];
}

function liveStop() {
  if (A.timer) { clearInterval(A.timer); A.timer = null; }
  A.playing = false;
}

function livePlay() {
  const steps = liveSteps();
  if (!steps.length) return;
  liveStop();
  A.playing = true;
  A.timer = setInterval(() => {
    if (A.i >= steps.length - 1) { liveStop(); paintLive(); return; }
    A.i += 1;
    paintLive();
  }, A.speed);
  paintLive();
}

function liveSeek(i) {
  const steps = liveSteps();
  A.i = Math.max(0, Math.min(i, Math.max(steps.length - 1, 0)));
  paintLive();
}

function viewLive(view, tr) {
  const steps = liveSteps();
  const prompt = (tr && (tr.prompt || $("#prompt").value)) || $("#prompt").value || "";
  const tokens = tr && tr.tokens ? tr.tokens : null;
  const nPrompt = (tr && tr.prefill && tr.prefill.n_tokens)
    || (tokens ? tokens.filter(t => t.source !== "generated").length : 0);
  const card = (state.card && state.card.card) || {};
  const nLayers = card.n_layers || (state.models.find(m => m.id === state.model) || {}).n_layers || 0;

  if (!steps.length) {
    if (!state.onboarded) {
      view.appendChild(onboardingCard());
    } else emptyPanel(view, "What you will see",
      "Five boxes: your text becomes tokens, the tokens pass through every block, " +
      "the last table scores every token the model knows, and one is chosen.",
      { offerRun: canRun(), needDeep: false });
    if (state.lastError) {
      const p = el("div", "panel");
      p.style.marginTop = "12px";
      p.innerHTML = "<h3>Last run failed</h3>";
      p.appendChild(el("div", "note err", state.lastError));
      view.appendChild(p);
    }
    view.appendChild(tryChips());
    return;
  }

  if (A.i >= steps.length) A.i = steps.length - 1;

  // ---- controls ----
  const bar = el("div", "live-bar");
  const playBtn = el("button", "btn btn-primary", "▶ Play");
  playBtn.onclick = () => { if (A.playing) { liveStop(); paintLive(); } else livePlay(); };
  bar.appendChild(playBtn);

  const prev = el("button", "btn btn-sm", "◀");
  prev.onclick = () => { liveStop(); liveSeek(A.i - 1); };
  bar.appendChild(prev);
  const next = el("button", "btn btn-sm", "▶");
  next.onclick = () => { liveStop(); liveSeek(A.i + 1); };
  bar.appendChild(next);

  const speedWrap = el("div", "speeds");
  for (const [label, ms] of [["fast", 500], ["slow", 1400], ["step", 2600]]) {
    const b = el("button", "seg" + (A.speed === ms ? " on" : ""), label);
    b.onclick = () => {
      A.speed = ms;
      if (A.playing) livePlay();
      renderView();
    };
    speedWrap.appendChild(b);
  }
  bar.appendChild(speedWrap);

  const scrub = el("input");
  scrub.type = "range"; scrub.min = "0"; scrub.max = String(steps.length - 1);
  scrub.value = String(A.i); scrub.className = "scrub";
  scrub.oninput = () => { liveStop(); liveSeek(+scrub.value); };
  bar.appendChild(scrub);
  const counter = el("span", "live-count", (A.i + 1) + " / " + steps.length);
  bar.appendChild(counter);
  view.appendChild(bar);

  // ---- the five boxes ----
  const pipe = el("div", "pipe");

  const b1 = el("div", "pbox");
  b1.innerHTML = "<div class='pbox-h'>1 · text</div>";
  const b1body = el("div", "pbox-body");
  b1body.appendChild(el("div", "ptext", prompt));
  b1body.appendChild(el("div", "pbox-foot", "what you typed"));
  b1.appendChild(b1body);
  pipe.appendChild(b1);
  pipe.appendChild(el("div", "parrow", "→"));

  const b2 = el("div", "pbox");
  b2.innerHTML = "<div class='pbox-h'>2 · tokens</div>";
  const b2body = el("div", "pbox-body");
  const bigN = el("div", "bignum", nPrompt ? nPrompt.toLocaleString() : "-");
  b2body.appendChild(bigN);
  const dots = el("div", "dots");
  const show = Math.min(nPrompt || (tokens ? tokens.length : 0), 64);
  for (let i = 0; i < show; i++) dots.appendChild(el("i", "dot"));
  if ((nPrompt || 0) > 64) dots.appendChild(el("i", "dot more"));
  b2body.appendChild(dots);
  b2body.appendChild(el("div", "pbox-foot",
    "tokens in: your words, plus the chat format around them"));
  b2.appendChild(b2body);
  pipe.appendChild(b2);
  pipe.appendChild(el("div", "parrow", "→"));

  const b3 = el("div", "pbox");
  b3.innerHTML = "<div class='pbox-h'>3 · " + (nLayers || "?") + " blocks</div>";
  const b3body = el("div", "pbox-body");
  const stack = el("div", "stack");
  const lines = Math.min(nLayers || 24, 40);
  for (let i = 0; i < lines; i++) {
    const ln = el("i", "stack-line");
    ln.style.setProperty("--d", (i * 35) + "ms");
    stack.appendChild(ln);
  }
  b3body.appendChild(stack);
  b3body.appendChild(el("div", "pbox-foot", "one pass through every block, top to bottom"));
  b3.appendChild(b3body);
  pipe.appendChild(b3);
  pipe.appendChild(el("div", "parrow", "→"));

  const b4 = el("div", "pbox wide");
  b4.innerHTML = "<div class='pbox-h'>4 · candidates <span class='dim'>top " +
    Math.min(6, steps[A.i].candidates ? steps[A.i].candidates.length : 0) + "</span></div>";
  const b4body = el("div", "pbox-body");
  const candBox = el("div", "live-cands");
  b4body.appendChild(candBox);
  b4body.appendChild(el("div", "pbox-foot", "every token the model knows, scored"));
  b4.appendChild(b4body);
  pipe.appendChild(b4);
  pipe.appendChild(el("div", "parrow", "→"));

  const b5 = el("div", "pbox");
  b5.innerHTML = "<div class='pbox-h'>5 · chosen</div>";
  const b5body = el("div", "pbox-body");
  const chosenBox = el("div", "chosen-box");
  b5body.appendChild(chosenBox);
  b5body.appendChild(el("div", "pbox-foot", "added to the text, then it runs again"));
  b5.appendChild(b5body);
  pipe.appendChild(b5);

  view.appendChild(pipe);

  // loop-back
  const loop = el("div", "loopback");
  loop.innerHTML = "<span>again, with one more token</span>";
  view.appendChild(loop);

  // ---- what each box does ----
  const legend = el("div", "panel live-legend");
  legend.innerHTML = "<h3>What each of the five boxes does</h3><ol>" +
    "<li>Your sentence is cut into tokens: words and pieces of words.</li>" +
    "<li>Each token is swapped for its row of numbers from the embedding table.</li>" +
    "<li>Those numbers pass through every block, one after another - that is the model's whole job.</li>" +
    "<li>The last table scores every token in the vocabulary. These are the top few.</li>" +
    "<li>One is picked and added to the text. Then it runs again for the next token.</li>" +
    "</ol>";
  view.appendChild(legend);

  // ---- stats ----
  const t = (tr && tr.timing) || {};
  const liveDecodeMs = steps.slice(1).reduce((a, s) => a + (s.duration_ms || 0), 0);
  const prefillMs = t.prefill_ms ?? (tr && tr.prefill && tr.prefill.duration_ms) ?? null;
  const tps = t.decode_tokens_per_sec ?? (liveDecodeMs > 0 && steps.length > 1
    ? (steps.length - 1) / (liveDecodeMs / 1000)
    : null);
  const totalMs = t.total_ms ?? (tr && tr._t0 ? (performance.now() - tr._t0) : null);
  const stats = el("div", "live-stats");
  const add = (value, label, sub) => {
    const d = el("div", "lstat");
    d.appendChild(el("div", "lstat-v", value));
    d.appendChild(el("div", "lstat-k", label));
    if (sub) d.appendChild(el("div", "lstat-s", sub));
    stats.appendChild(d);
  };
  const stopLabel = { eos: "end token", context: "context full", max_tokens: "your cap", cancelled: "stopped by you" };
  add(String(steps.length), "loops", "one per generated token");
  add(stopLabel[t.stop_reason] || (state.running ? "running…" : "-"), "stopped because", "");
  add(tps ? tps.toFixed(1) : "-", "tokens / second", "measured");
  add(String(nPrompt), "tokens in the prompt", "");
  add(prefillMs ? (prefillMs / 1000).toFixed(2) + " s" : "-", "prefill", "the prompt, once");
  add(totalMs ? (totalMs / 1000).toFixed(2) + " s" : "-", "total", "measured");
  view.appendChild(stats);

  paintLive();
}

function paintLive() {
  const steps = liveSteps();
  if (!steps.length) return;
  const st = steps[Math.min(A.i, steps.length - 1)];

  const play = document.querySelector(".live-bar .btn-primary");
  if (play) play.textContent = A.playing ? "⏸ Pause" : "▶ Play";
  const counter = document.querySelector(".live-count");
  if (counter) counter.textContent = (A.i + 1) + " / " + steps.length;
  const scrub = document.querySelector(".scrub");
  if (scrub && document.activeElement !== scrub) scrub.value = String(A.i);

  // box 3 sweeps once per step, so you can see the pass happen
  const stack = document.querySelector(".stack");
  if (stack) {
    stack.classList.remove("sweep");
    void stack.offsetWidth;
    stack.classList.add("sweep");
  }

  const candBox = document.querySelector(".live-cands");
  if (candBox) {
    candBox.innerHTML = "";
    const maxP = Math.max(...(st.candidates || []).map(c => c.prob || 0), 0.0001);
    for (const c of (st.candidates || []).slice(0, 6)) {
      const row = el("div", "lrow" + (c.chosen ? " on" : ""));
      const txt = el("span", "lrow-t", JSON.stringify(c.text));
      const track = el("span", "lrow-bar");
      const fill = el("span", "lrow-fill");
      fill.style.width = Math.max(2, 100 * (c.prob || 0) / maxP) + "%";
      track.appendChild(fill);
      const pct = el("span", "lrow-p", fmtPct(c.prob));
      row.appendChild(txt); row.appendChild(track); row.appendChild(pct);
      candBox.appendChild(row);
    }
  }

  const chosenBox = document.querySelector(".chosen-box");
  if (chosenBox && st.chosen) {
    chosenBox.innerHTML = "";
    const chip = el("div", "chosen-token", st.chosen.text);
    chosenBox.appendChild(chip);
    chosenBox.appendChild(el("div", "chosen-p",
      fmtPct(st.chosen.prob) + (st.sampling && st.sampling.entropy_bits !== undefined
        ? " · " + st.sampling.entropy_bits.toFixed(2) + " bits" : "")));
  }
}

/* ---- tokens ---- */
async function viewTokens(view, tr) {
  const text = $("#prompt").value || "";
  const rendered = tr && tr.rendered_prompt && tr.template === "chat";
  let tokens = tr && tr.tokens ? tr.tokens : null;
  let source = "trace";

  if (!tokens && state.model && text) {
    try {
      const data = await api("/api/tokenize", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: state.model, text }),
      });
      tokens = data.tokens;
      source = "live";
    } catch (e) {
      emptyPanel(view, "Tokenisation failed", e.message, {});
      return;
    }
  }

  const head = el("div", "panel");
  head.innerHTML = "<h3>How the model reads your text</h3>";

  // A chat model never sees your sentence alone: it sees the template around it.
  if (rendered && tokens) {
    const bar = el("div", "wbar");
    for (const [mode, label] of [["mine", "your text"], ["full", "what the model received (" + tokens.length + " tokens)"]]) {
      const lab = el("label", "wtoggle");
      const rb = el("input");
      rb.type = "radio"; rb.name = "tokmode"; rb.checked = (state.tokMode || "mine") === mode;
      rb.onchange = async () => {
        state.tokMode = mode;
        if (mode === "full") { renderView(); return; }
        await retokenizeYourText();
      };
      lab.appendChild(rb);
      lab.appendChild(document.createTextNode(" " + label));
      bar.appendChild(lab);
    }
    head.appendChild(bar);
    if ((state.tokMode || "mine") === "mine") {
      head.appendChild(el("div", "note",
        "This is your sentence on its own. The model actually received the full prompt with the " +
        "chat template around it - switch to \"what the model received\" to see all " +
        tokens.length + " tokens, including the " +
        (tokens.filter(t => t.special).length) + " special ones."));
    }
  }
  if (tokens && rendered && (state.tokMode || "mine") === "mine") {
    if (!state.mineTokens || state.mineText !== text) {
      state.mineText = text;
      retokenizeYourText();
    }
    if (state.mineTokens) tokens = state.mineTokens;
  }

  if (!tokens || !tokens.length) {
    head.appendChild(el("div", "note",
      "Type in the prompt box above to tokenise it immediately."));
    const row = el("div", "empty-actions");
    const b = el("button", "btn btn-primary btn-sm", "Use default prompt");
    b.onclick = () => { $("#prompt").value = "The capital of France is"; renderView(); };
    row.appendChild(b);
    head.appendChild(row);
    view.appendChild(head);
    return;
  }

  const n = tokens.length;
  const chars = tokens.reduce((a, t) => a + (t.text || "").length, 0);
  const special = tokens.filter(t => t.special).length;
  const bytes = tokens.reduce((a, t) => a + (t.n_bytes || 0), 0);
  const bar = el("div", "tokstats");
  for (const [k, v] of [
    ["tokens", n],
    ["characters", chars],
    ["bytes", bytes],
    ["chars / token", (chars / Math.max(n, 1)).toFixed(2)],
    ["special", special],
  ]) {
    const c = el("div", "kv");
    c.appendChild(el("span", "k", k));
    c.appendChild(el("span", "v", String(v)));
    bar.appendChild(c);
  }
  head.appendChild(bar);
  head.appendChild(el("div", "note",
    "Each box is one token: the id the model sees on top, the exact text below. " +
    "The colour marks its kind - a leading space is part of the token, which is why " +
    "\" France\" and \"France\" are different ids."));
  view.appendChild(head);

  // chips
  const strip = el("div", "tokens");
  for (const t of tokens) {
    const kind = t.special ? "special" : (t.source === "generated" ? "gen" : (t.type === "byte" ? "byte" : "normal"));
    const chip = el("div", "tok tok-" + kind);
    chip.appendChild(el("span", "tid", t.id >= 0 ? "#" + t.id : "?"));
    const raw = t.text === undefined ? "" : t.text;
    const tp = el("span", "tp");
    tp.textContent = raw.replace(/\n/g, "⏎").replace(/\t/g, "⇥");
    if (!raw.trim() && raw.length) tp.classList.add("ws-only");
    chip.appendChild(tp);
    const meta = [];
    meta.push("id " + t.id);
    if (t.piece) meta.push("piece " + JSON.stringify(t.piece));
    meta.push((t.n_bytes || 0) + " bytes");
    if (t.hex) meta.push("0x" + t.hex);
    else if (t.bytes && t.bytes.length) meta.push("0x" + t.bytes.map(b => b.toString(16).padStart(2, "0")).join(""));
    if (t.prob) meta.push("p=" + fmtPct(t.prob));
    if (t.offset !== undefined && t.offset !== null) meta.push("char " + t.offset);
    chip.title = meta.join(" · ");
    strip.appendChild(chip);
  }
  const sp = el("div", "panel");
  sp.style.marginTop = "12px";
  sp.appendChild(strip);
  view.appendChild(sp);

  // table
  const tp2 = el("div", "panel");
  tp2.style.marginTop = "12px";
  tp2.innerHTML = "<h3>Every token, field by field</h3>";
  const table = el("table", "data");
  const hr = el("tr");
  for (const [k, cls] of [["#", "num"], ["id", "num"], ["piece", ""], ["text", ""],
                          ["bytes", "num"], ["hex", ""], ["char", "num"]]) {
    hr.appendChild(el("th", cls, k));
  }
  table.appendChild(hr);
  for (const t of tokens) {
    const r = el("tr");
    r.appendChild(el("td", "num", String(t.index ?? "")));
    r.appendChild(el("td", "num", String(t.id)));
    r.appendChild(el("td", "", JSON.stringify(t.piece || "")));
    r.appendChild(el("td", "", JSON.stringify(t.text ?? "")));
    r.appendChild(el("td", "num", String(t.n_bytes ?? "")));
    const hex = t.hex || (t.bytes ? t.bytes.map(b => b.toString(16).padStart(2, "0")).join("") : "");
    r.appendChild(el("td", "dim", hex));
    r.appendChild(el("td", "num", t.offset === null || t.offset === undefined ? "" : String(t.offset)));
    table.appendChild(r);
  }
  const twrap = el("div", "tablewrap");
  twrap.appendChild(table);
  tp2.appendChild(twrap);
  view.appendChild(tp2);
}

/* ---- attention ---- */
function viewAttention(view, tr) {
  if (!tr || !tr.prefill || !tr.prefill.attention) {
    emptyPanel(view, "Attention - what each token looked at",
      "Every head keeps a weight for every earlier token: that is the matrix below. It lives " +
      "inside the model's tensors, so it is only readable when nayan has loaded the weights.",
      { needDeep: true, offerRun: isDeepModel() });
    return;
  }
  const attn = tr.prefill.attention;
  const wrap = el("div", "attn-wrap");

  const head = el("div", "panel");
  head.innerHTML = "<h3>What the last prompt token looked at <span class='sub'>" +
    attn.n_layers + " layers × " + attn.n_heads + " heads × " + attn.n_keys + " keys</span></h3>";
  if (attn.peak) {
    head.appendChild(el("div", "note",
      "Strongest single edge: layer " + attn.peak.layer + ", head " + attn.peak.head +
      " → position " + attn.peak.position + " (" + JSON.stringify(attn.peak.token) + ") at " +
      attn.peak.weight.toFixed(2) + ". Mean entropy " + (attn.mean_entropy_bits ?? "?") + " bits."));
  }
  wrap.appendChild(head);

  // layer strip
  const stripPanel = el("div", "panel");
  stripPanel.innerHTML = "<h3>Pick a layer <span class='sub'>colour = attention entropy (dark = focused, bright = spread out)</span></h3>";
  const strip = el("div", "layer-strip");
  const ent = attn.entropy || [];
  const maxEnt = Math.max(0.0001, ...ent.map(e => Math.max(...e)));
  ent.forEach((heads, i) => {
    const mean = heads.reduce((a, b) => a + b, 0) / Math.max(heads.length, 1);
    const cell = el("div", "layer-cell", String(i));
    const t = Math.min(1, mean / maxEnt);
    cell.style.background = "hsl(" + (200 - 40 * t) + ", " + (35 + 45 * t) + "%, " + (18 + 42 * t) + "%)";
    cell.style.color = t > 0.55 ? "#08121a" : "#7f8a9e";
    if (i === state.selLayer) cell.classList.add("sel");
    cell.onclick = () => { state.selLayer = i; renderView(); };
    strip.appendChild(cell);
  });
  stripPanel.appendChild(strip);
  wrap.appendChild(stripPanel);

  // heatmap
  const sel = Math.min(state.selLayer, attn.rows.length - 1);
  const panel = el("div", "panel");
  panel.innerHTML = "<h3>Layer " + sel + " - one row per head <span class='sub'>hover a cell</span></h3>";
  const modeBar = el("div", "wbar");
  for (const [mode, label] of [["head", "scale each head to its own max"],
                               ["absolute", "absolute weights (0 to 1)"]]) {
    const lab = el("label", "wtoggle");
    const rb = el("input");
    rb.type = "radio"; rb.name = "attnmode"; rb.checked = (state.attnScale || "head") === mode;
    rb.onchange = () => { state.attnScale = mode; renderView(); };
    lab.appendChild(rb);
    lab.appendChild(document.createTextNode(" " + label));
    modeBar.appendChild(lab);
  }
  panel.appendChild(modeBar);
  const canvas = el("canvas", "heat");
  canvas.height = Math.max(60, attn.rows[sel].length * 22);
  panel.appendChild(canvas);
  const legend = el("div", "legend");
  legend.innerHTML = '<span>0</span><span class="swatch"></span><span>' +
    ((state.attnScale || "head") === "absolute" ? "1" : "head max") + '</span>' +
    '<span style="margin-left:12px">columns are key positions; the rightmost column is the newest token</span>';
  panel.appendChild(legend);
  wrap.appendChild(panel);
  view.appendChild(wrap);

  requestAnimationFrame(() => drawHeat(canvas, attn.rows[sel], attn.tokens,
                                       attn.key_offset || 0, state.attnScale || "head"));
}

function drawHeat(canvas, rows, tokens, offset, scaleMode) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 900;
  const h = canvas.height;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  canvas.style.height = h + "px";
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  const labelW = 52;
  const cols = rows[0] ? rows[0].length : 0;
  const cellW = Math.max(1, (w - labelW) / Math.max(cols, 1));
  const cellH = h / Math.max(rows.length, 1);

  ctx.font = "10px ui-monospace, monospace";
  ctx.fillStyle = "#8b93a7";
  ctx.textBaseline = "middle";

  // Per-head scaling: every head's row is normalised to its own maximum, so a
  // head that spreads 0.02 across 35 keys is still readable. Absolute keeps the
  // real weights, which is what you want when comparing heads.
  const rowMax = rows.map(r => Math.max(...r, 1e-9));
  for (let r = 0; r < rows.length; r++) {
    ctx.fillStyle = "#8b93a7";
    ctx.fillText("h" + r, 6, r * cellH + cellH / 2);
    for (let c = 0; c < cols; c++) {
      const raw = Math.max(0, Math.min(1, rows[r][c]));
      const v = scaleMode === "absolute" ? raw : Math.min(1, raw / rowMax[r]);
      const t = Math.pow(v, 0.65);           // lift the low end into view
      const R = Math.round(10 + 46 * t * t);
      const G = Math.round(13 + 212 * Math.pow(t, 1.4));
      const B = Math.round(20 + 235 * Math.pow(t, 0.9));
      ctx.fillStyle = "rgb(" + R + "," + G + "," + B + ")";
      ctx.fillRect(labelW + c * cellW, r * cellH, Math.max(cellW - 0.6, 0.6), cellH - 0.6);
    }
  }

  canvas._geom = { labelW, cellW, cellH, cols, rows, tokens, offset };
  canvas.onmousemove = (e) => {
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left, y = e.clientY - rect.top;
    const c = Math.floor((x - labelW) / cellW);
    const r = Math.floor(y / cellH);
    if (c < 0 || c >= cols || r < 0 || r >= rows.length) { hideTip(); return; }
    const tok = tokens[c] !== undefined ? tokens[c] : "?";
    showTip(e.clientX, e.clientY,
      "layer " + state.selLayer + " · head " + r + "\nposition " + (c + offset) + " · " + JSON.stringify(tok) +
      "\nweight " + rows[r][c].toFixed(3) +
      (scaleMode === "head" ? "  (" + Math.round(100 * rows[r][c] / rowMax[r]) + "% of this head's max)" : ""));
  };
  canvas.onmouseleave = hideTip;
}

function showTip(x, y, text) {
  const tip = $("#tip");
  tip.hidden = false;
  tip.style.whiteSpace = "pre";
  tip.textContent = text;
  tip.style.left = Math.min(x + 14, window.innerWidth - 340) + "px";
  tip.style.top = (y + 14) + "px";
}
function hideTip() { $("#tip").hidden = true; }

/* ---- layers ---- */
function viewLayers(view, tr) {
  const layers = tr && tr.prefill ? tr.prefill.layers : null;
  if (!layers || !layers.length) {
    emptyPanel(view, "Layers - the logit lens",
      "Each row takes a block's output, applies the model's own final norm and unembedding, " +
      "and reads what it would have predicted. That needs the weights, so it needs a model " +
      "loaded from them.",
      { needDeep: true, offerRun: isDeepModel() });
    return;
  }

  const final = (tr.prefill.candidates || [])[0] || null;
  const finalId = final ? final.id : null;
  const finalText = final ? final.text : "?";

  // where does the model commit to the token it finally emitted?
  const series = layers.map(L => {
    const hit = (L.logit_lens || []).find(x => x.id === finalId);
    return hit ? hit.prob : 0;
  });
  const firstSeen = series.findIndex(p => p > 0);
  const firstTop = layers.findIndex(L => L.logit_lens && L.logit_lens[0] && L.logit_lens[0].id === finalId);
  const firstSure = series.findIndex(p => p >= 0.5);

  const p = el("div", "panel");
  p.innerHTML = "<h3>Logit lens <span class='sub'>what the model would have said if it stopped at each layer</span></h3>";

  const finding = el("div", "finding");
  const bits = [];
  if (firstSeen >= 0) bits.push("<b>" + esc(JSON.stringify(finalText)) + "</b> first appears at layer <b>" + firstSeen + "</b>");
  if (firstTop >= 0) bits.push("becomes the top choice at layer <b>" + firstTop + "</b>");
  if (firstSure >= 0) bits.push("is more likely than everything else from layer <b>" + firstSure + "</b>");
  finding.innerHTML = bits.length
    ? bits.join(" · ") + " <span class='dim'>- of " + layers.length + " layers</span>"
    : "The final choice never becomes the top prediction in the layers below the output.";
  p.appendChild(finding);

  const conf = layers.map(L => (L.logit_lens && L.logit_lens[0]) ? L.logit_lens[0].prob : 0);
  p.appendChild(probChart(conf, series, layers, finalText, firstTop, final));
  const legend = el("div", "note");
  legend.innerHTML =
    "The <b>upper curve</b> is how confident each layer is about its own top prediction - the model " +
    "sharpening as it goes. The <b>second curve</b> is the probability it gave the token it finally " +
    "emitted, drawn only where that token is in the layer's top 5; a gap means that layer had not " +
    "thought of it yet.";
  p.appendChild(legend);
  view.appendChild(p);

  // the table, with a bar per row so the numbers read at a glance
  const tp = el("div", "panel");
  tp.style.marginTop = "12px";
  tp.innerHTML = "<h3>Layer by layer</h3>";
  const table = el("table", "data lens");
  const hr = el("tr");
  for (const [k, cls] of [["layer", "num"], ["state size", "num"], ["moved", "num"],
                          ["attn entropy", "num"], ["would say", ""], ["p", "num"]]) {
    hr.appendChild(el("th", cls, k));
  }
  table.appendChild(hr);
  for (const L of layers) {
    const top = (L.logit_lens || [])[0];
    const isFinal = top && top.id === finalId;
    const r = el("tr", isFinal ? "hit" : "");
    r.appendChild(el("td", "num", String(L.layer)));
    r.appendChild(el("td", "num", L.hidden_norm ? L.hidden_norm.toFixed(1) : "-"));
    r.appendChild(el("td", "num", L.hidden_delta ? L.hidden_delta.toFixed(1) : "-"));
    r.appendChild(el("td", "num", L.attn_entropy_bits ? L.attn_entropy_bits.toFixed(2) : "-"));
    const say = el("td", "say");
    const txt = el("span", "say-t", top ? JSON.stringify(top.text) : "-");
    say.appendChild(txt);
    if (top) {
      const bar = el("span", "say-bar");
      const fill = el("span", "say-fill");
      fill.style.width = Math.max(1, 100 * top.prob) + "%";
      if (isFinal) fill.style.background = "var(--green)";
      bar.appendChild(fill);
      say.appendChild(bar);
    }
    r.appendChild(say);
    const pd = el("td", "num", top ? fmtPct(top.prob) : "-");
    if (isFinal) pd.style.color = "var(--green)";
    r.appendChild(pd);
    table.appendChild(r);
  }
  const twrap = el("div", "tablewrap");
  twrap.appendChild(table);
  tp.appendChild(twrap);
  view.appendChild(tp);

  const cp = el("div", "panel");
  cp.style.marginTop = "12px";
  cp.innerHTML = "<h3>Residual stream <span class='sub'>how far the state travels from the embedding</span></h3>";
  cp.appendChild(lineChart(layers.map(l => l.hidden_norm || 0), layers.map(l => l.hidden_delta || 0)));
  view.appendChild(cp);
}

function lineChart(norms, deltas) {
  const W = 900, H = 180, pad = 34;
  const maxV = Math.max(1, ...norms, ...deltas);
  const n = norms.length;
  const x = i => pad + (W - pad * 2) * (i / Math.max(n - 1, 1));
  const y = v => H - pad - (H - pad * 2) * (v / maxV);
  const path = (arr) => arr.map((v, i) => (i ? "L" : "M") + x(i).toFixed(1) + "," + y(v).toFixed(1)).join(" ");
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 " + W + " " + H);
  svg.setAttribute("width", "100%");
  svg.innerHTML =
    '<line x1="' + pad + '" y1="' + (H - pad) + '" x2="' + (W - pad) + '" y2="' + (H - pad) + '" stroke="var(--line)"/>' +
    '<line x1="' + pad + '" y1="' + pad + '" x2="' + pad + '" y2="' + (H - pad) + '" stroke="var(--line)"/>' +
    '<path d="' + path(norms) + '" fill="none" stroke="var(--cyan)" stroke-width="2"/>' +
    '<path d="' + path(deltas) + '" fill="none" stroke="var(--purple)" stroke-width="1.6" stroke-dasharray="4 3"/>' +
    '<text x="' + pad + '" y="16" fill="var(--cyan)" font-size="11" font-family="ui-monospace">state norm</text>' +
    '<text x="' + (pad + 90) + '" y="16" fill="var(--purple)" font-size="11" font-family="ui-monospace">change per layer</text>' +
    '<text x="' + (W - pad - 40) + '" y="' + (H - 12) + '" fill="var(--dim)" font-size="11" font-family="ui-monospace">layer</text>';
  return svg;
}

function probChart(conf, series, layers, finalText, firstTop, final) {
  const W = 900, H = 170, pad = 30;
  const n = series.length;
  const x = i => pad + (W - pad * 2) * (n === 1 ? 0.5 : i / (n - 1));
  const y = v => H - pad - (H - pad * 2) * Math.min(1, v);
  const line = arr => {
    let d = "", open = false;
    arr.forEach((v, i) => {
      if (v === null || v === undefined) { open = false; return; }
      d += (open ? "L" : "M") + x(i).toFixed(1) + "," + y(v).toFixed(1);
      open = true;
    });
    return d;
  };
  const confPath = line(conf);
  const finalPath = line(series.map(v => (v > 0 ? v : null)));
  // the shaded area follows the layer's own confidence
  const area = confPath + " L" + x(n - 1).toFixed(1) + "," + (H - pad) +
               " L" + x(0).toFixed(1) + "," + (H - pad) + " Z";
  const marks = [];
  if (firstTop >= 0) {
    marks.push('<line x1="' + x(firstTop).toFixed(1) + '" y1="' + pad + '" x2="' + x(firstTop).toFixed(1) +
      '" y2="' + (H - pad) + '" stroke="var(--green)" stroke-dasharray="3 3" stroke-width="1"/>');
    const lx = Math.min(x(firstTop) + 4, W - pad - 62);
    marks.push('<text x="' + lx.toFixed(1) + '" y="' + (pad + 10) +
      '" fill="var(--green)" font-size="10" font-family="ui-monospace">top choice</text>');
  }
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 " + W + " " + H);
  svg.setAttribute("width", "100%");
  svg.innerHTML =
    '<defs><linearGradient id="lg" x1="0" y1="0" x2="0" y2="1">' +
    '<stop offset="0%" stop-color="var(--green)" stop-opacity="0.30"/>' +
    '<stop offset="100%" stop-color="var(--green)" stop-opacity="0"/></linearGradient></defs>' +
    '<line x1="' + pad + '" y1="' + (H - pad) + '" x2="' + (W - pad) + '" y2="' + (H - pad) + '" stroke="var(--line)"/>' +
    '<path d="' + area + '" fill="url(#lg)"/>' +
    '<path d="' + confPath + '" fill="none" stroke="var(--cyan)" stroke-width="2"/>' +
    '<path d="' + finalPath + '" fill="none" stroke="var(--green)" stroke-width="2.4"/>' +
    marks.join("") +
    '<text x="' + pad + '" y="14" fill="var(--dim)" font-size="10" font-family="ui-monospace">100%</text>' +
    '<text x="' + pad + '" y="' + (H - pad + 14) + '" fill="var(--dim)" font-size="10" font-family="ui-monospace">layer 0</text>' +
    '<text x="' + (W - pad - 46) + '" y="' + (H - pad + 14) + '" fill="var(--dim)" font-size="10" font-family="ui-monospace">layer ' + (n - 1) + '</text>';
  return svg;
}

/* ---- weights: the numbers inside the file ---- *//* ---- weights: the numbers inside the file ---- */
const W = { map: null, block: 0, tensor: null, codes: false, tail: false, data: null,
            loading: false, err: null, token: null, tokenData: null };

function isLocalGgufModel(m) {
  return !!(m && m.id && (m.id.startsWith("gguf:") || (m.id.startsWith("ollama:") && !m.id.endsWith(":cloud"))));
}

function weightsSupported() {
  return state.model && isLocalGgufModel({ id: state.model });
}

async function loadWeightsMap() {
  if (W.map || W.loading) return;
  W.loading = true;
  try {
    W.map = await api("/api/weights/map?model=" + encodeURIComponent(state.model));
    W.err = null;
    // open something worth looking at: a quantised attention table, not a norm vector
    const tensors = W.map.layers.length ? W.map.layers[0].tensors : [];
    const first = tensors.find(t => t.role === "attn.q")
      || tensors.find(t => t.dtype !== "F32" && t.dtype !== "F16")
      || tensors[0];
    if (first) await selectTensor(first.name);
  } catch (e) {
    W.err = e.message;
  } finally {
    W.loading = false;
  }
}

async function selectTensor(name) {
  W.tensor = name;
  W.data = null;
  renderView();
  try {
    const q = new URLSearchParams({
      model: state.model, name,
      rows: W.tail ? 6 : 8, cols: W.tail ? 6 : 10,
      tail: W.tail ? "true" : "false",
    });
    W.data = await api("/api/weights/tensor?" + q.toString());
  } catch (e) {
    W.data = { error: e.message };
  }
  if (state.tab === "weights") renderView();
}

function viewWeights(view) {
  if (!weightsSupported()) {
    const p = el("div", "panel empty-panel");
    p.innerHTML = "<h3>The numbers inside the file</h3>" +
      "<div class='note'>This view opens a GGUF file and decodes its weights. It works for " +
      "<code>gguf:</code> and <code>ollama:</code> models - a Hugging Face repo or a cloud " +
      "endpoint keeps its weights somewhere nayan cannot read.</div>";
    const ggufs = state.models.filter(isLocalGgufModel);
    const row = el("div", "empty-actions");
    for (const gm of ggufs.slice(0, 3)) {
      const b = el("button", "btn btn-sm", "Open " + gm.name);
      b.onclick = () => selectModel(gm.id);
      row.appendChild(b);
    }
    const dl = el("button", "btn btn-primary btn-sm", "Get a GGUF model");
    dl.onclick = () => {
      $("#drawer").hidden = false;
      const q = $("#dl-query");
      if (q && !q.value) q.value = "gguf";
    };
    row.appendChild(dl);
    p.appendChild(row);
    view.appendChild(p);
    return;
  }
  if (!W.map) {
    loadWeightsMap();
    const p = el("div", "panel");
    p.innerHTML = "<h3>Opening the file…</h3>";
    if (W.err) p.appendChild(el("div", "note", W.err));
    view.appendChild(p);
    return;
  }

  const m = W.map;
  const t = m.totals;

  // Two panes: the map on the left, the numbers on the right, both visible at
  // once. The numbers never sit below the map.
  const layout = el("div", "wlayout");
  const left = el("div", "wleft");
  const right = el("div", "wright");

  // ---- left: the structure ----
  const head = el("div", "whead");
  head.innerHTML = "<b>" + esc(m.name) + "</b> " +
    "<span class='dim'>" + esc(m.architecture) + " · " + t.tensor_count + " tables · " +
    fmtCount(t.weights) + " numbers · " + t.bits_per_weight + " bits/weight</span>";
  left.appendChild(head);

  const inPanel = el("div", "wsec");
  inPanel.appendChild(el("div", "wsec-h", "way in"));
  const inRow = el("div", "wcards");
  for (const e of m.way_in) inRow.appendChild(tensorCard(e));
  inPanel.appendChild(inRow);

  if (m.way_in.some(e => e.role === "embedding")) {
    const look = el("div", "wlook");
    const inp = el("input");
    inp.placeholder = "a word → its vector";
    inp.value = W.token || "";
    const btn = el("button", "btn btn-sm", "Show");
    const go = async () => {
      const text = inp.value;
      if (!text) return;
      W.token = text; W.tokenData = null; renderView();
      try {
        const tk = await api("/api/tokenize", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model: state.model, text }),
        });
        const first = (tk.tokens || [])[0];
        if (!first) { W.tokenData = { error: "that text tokenised to nothing" }; renderView(); return; }
        W.tokenData = await api("/api/weights/token?model=" +
          encodeURIComponent(state.model) + "&token_id=" + first.id + "&limit=40");
        W.tokenData.first_token = first;
      } catch (e) {
        W.tokenData = { error: e.message };
      }
      if (state.tab === "weights") renderView();
    };
    btn.onclick = go;
    inp.onkeydown = (e) => { if (e.key === "Enter") go(); };
    look.appendChild(inp); look.appendChild(btn);
    inPanel.appendChild(look);

    const d = W.tokenData;
    if (d && d.error) inPanel.appendChild(el("div", "note", d.error));
    if (d && d.values) {
      const box = el("div", "wvec");
      box.appendChild(el("div", "wvec-cap",
        JSON.stringify(d.token) + " → token " + d.token_id + ", row " + d.token_id +
        " of " + d.vocab_size.toLocaleString() + " · " + d.dim + " numbers · first " + d.shown));
      const bars = el("div", "wvec-bars");
      const max = Math.max(...d.values.map(v => Math.abs(v)), 1e-9);
      for (const v of d.values) {
        const b = el("div", "wvec-bar" + (v < 0 ? " neg" : ""));
        b.style.height = Math.max(2, 40 * Math.abs(v) / max) + "px";
        b.title = v.toFixed(5);
        bars.appendChild(b);
      }
      box.appendChild(bars);
      inPanel.appendChild(box);
    }
  }
  left.appendChild(inPanel);

  const blockPanel = el("div", "wsec");
  blockPanel.appendChild(el("div", "wsec-h", "every block · pick one"));
  const strip = el("div", "wstrip");
  for (const layer of m.layers) {
    const b = el("button", "wblk" + (layer.layer === W.block ? " on" : ""), String(layer.layer));
    b.onclick = () => {
      W.block = layer.layer;
      const first = layer.tensors[0];
      if (first) selectTensor(first.name); else renderView();
    };
    strip.appendChild(b);
  }
  blockPanel.appendChild(strip);

  const layer = m.layers.find(l => l.layer === W.block) || m.layers[0];
  if (layer) {
    const flow = el("div", "wflow");
    const groups = [
      ["steady", layer.tensors.filter(x => x.role.includes("norm"))],
      ["at the same time", layer.tensors.filter(x => ["attn.q", "attn.k", "attn.v", "mlp.gate", "mlp.up"].includes(x.role))],
      ["then mix", layer.tensors.filter(x => ["attn.out", "mlp.down"].includes(x.role))],
    ];
    for (const [label, items] of groups) {
      if (!items.length) continue;
      const col = el("div", "wcol");
      col.appendChild(el("div", "wcol-h", label));
      for (const e of items) col.appendChild(tensorCard(e));
      flow.appendChild(col);
    }
    blockPanel.appendChild(flow);
  }
  left.appendChild(blockPanel);

  const outPanel = el("div", "wsec");
  outPanel.appendChild(el("div", "wsec-h", "way out"));
  const outRow = el("div", "wcards");
  for (const e of m.way_out) outRow.appendChild(tensorCard(e));
  outPanel.appendChild(outRow);
  left.appendChild(outPanel);

  // ---- right: the numbers ----
  right.appendChild(renderTensorPanel());

  layout.appendChild(left);
  layout.appendChild(right);
  view.appendChild(layout);
}

function tensorCard(e, hint) {
  const c = el("button", "wcard" + (e.name === W.tensor ? " on" : ""));
  const short = e.role.replace("attn.", "attn ").replace("mlp.", "ffn ");
  c.innerHTML = "<b>" + esc(short) + "</b>" +
    "<span>" + esc(e.dtype) + " · " + e.shape.slice().reverse().join("×") + "</span>" +
    (hint ? "<i>" + esc(hint) + "</i>" : "");
  c.title = e.name + " · " + (e.weights).toLocaleString() + " weights · " + fmtBytes(e.bytes);
  c.onclick = () => selectTensor(e.name);
  return c;
}

function renderTensorPanel() {
  const p = el("div", "panel wnum");
  const d = W.data;
  if (!d) { p.innerHTML = "<h3>Reading the table…</h3>"; return p; }
  if (d.error) { p.innerHTML = "<h3>The numbers</h3>"; p.appendChild(el("div", "note", d.error)); return p; }

  p.innerHTML = "<h3>" + esc(d.name) + " <span class='sub'>" + esc(d.dtype) + " · " +
    d.total_rows.toLocaleString() + " × " + d.total_cols.toLocaleString() + " = " +
    d.count.toLocaleString() + " numbers</span></h3>";
  p.appendChild(el("div", "note", d.describe || ""));

  if (!d.values) {
    p.appendChild(el("div", "note", d.note || "This table's packing is not decoded."));
    return p;
  }

  // controls
  const bar = el("div", "wbar");
  const hasCodes = d.codes && d.codes.length && d.codes[0].length;
  if (hasCodes) {
    const lab = el("label", "wtoggle");
    const cb = el("input");
    cb.type = "checkbox"; cb.checked = W.codes;
    cb.onchange = () => { W.codes = cb.checked; renderView(); };
    lab.appendChild(cb);
    lab.appendChild(document.createTextNode(" show the codes the file really stores (" +
      d.code_levels + " levels)"));
    bar.appendChild(lab);
  }
  const tl = el("label", "wtoggle");
  const tb = el("input");
  tb.type = "checkbox"; tb.checked = W.tail;
  tb.onchange = () => { W.tail = tb.checked; selectTensor(W.tensor); };
  tl.appendChild(tb);
  tl.appendChild(document.createTextNode(" read the far corner"));
  bar.appendChild(tl);
  p.appendChild(bar);

  // grid
  const showCodes = hasCodes && W.codes;
  const grid = showCodes ? d.codes : d.values;
  let max = 0;
  if (!showCodes) for (const row of grid) for (const v of row) max = Math.max(max, Math.abs(v || 0));
  const table = el("table", "wgrid");
  const thead = el("thead");
  const hr = el("tr");
  hr.appendChild(el("th", "r", ""));
  for (const c of d.col_ids) hr.appendChild(el("th", "", String(c)));
  thead.appendChild(hr);
  table.appendChild(thead);
  const tbody = el("tbody");
  d.row_ids.forEach((rid, i) => {
    const tr = el("tr");
    tr.appendChild(el("th", "r", String(rid)));
    for (const v of grid[i]) {
      const td = el("td", "", showCodes ? String(v) : (v === null ? "n/a" : v.toFixed(4)));
      if (showCodes) {
        const a = d.code_levels > 1 ? v / (d.code_levels - 1) : 0;
        td.style.background = "color-mix(in srgb, var(--cyan) " + Math.round(4 + 70 * a) + "%, transparent)";
        td.style.color = a > 0.55 ? "#08121a" : "var(--text)";
      } else {
        const a = max ? Math.min(1, Math.abs(v) / max) : 0;
        const tone = v < 0 ? "var(--red)" : "var(--cyan)";
        td.style.background = "color-mix(in srgb, " + tone + " " + Math.round(5 + 75 * Math.pow(a, 0.8)) + "%, transparent)";
        td.style.color = a > 0.6 ? "#08121a" : "var(--text)";
      }
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  });
  table.appendChild(tbody);
  const wrap = el("div", "wgrid-wrap");
  wrap.appendChild(table);
  p.appendChild(wrap);

  const foot = el("div", "note");
  foot.textContent = W.tail
    ? "The last rows and columns of a " + d.total_rows.toLocaleString() + " × " + d.total_cols.toLocaleString() + " table."
    : "The top-left corner. Tick “read the far corner” to see how far this table really goes.";
  p.appendChild(foot);

  // stats + histogram
  const st = d.stats;
  if (st && !st.note) {
    const sp = el("div", "wstats");
    const items = [
      ["stored as", st.dtype + " · " + st.bits_per_weight + " bits/weight"],
      ["range", st.min.toFixed(4) + " … " + st.max.toFixed(4)],
      ["mean", st.mean.toFixed(5)],
      ["std", st.std.toFixed(4)],
      ["exact zeros", (st.zero_fraction * 100).toFixed(1) + "%"],
      ["sampled", st.sampled.toLocaleString() + " numbers"],
    ];
    for (const [k, v] of items) {
      const cell = el("div", "kv");
      cell.appendChild(el("span", "k", k));
      cell.appendChild(el("span", "v", v));
      sp.appendChild(cell);
    }
    p.appendChild(sp);

    if (st.histogram && Object.keys(st.histogram).length) {
      const h = el("div", "whist");
      const entries = Object.entries(st.histogram).sort((a, b) => Number(a[0]) - Number(b[0]));
      const peak = Math.max(...entries.map(e => e[1]));
      h.appendChild(el("div", "note", "Which codes the file actually uses, across " +
        st.blocks_sampled.toLocaleString() + " sampled blocks:"));
      const bars = el("div", "whist-bars");
      for (const [code, n] of entries) {
        const b = el("div", "whist-bar");
        b.style.height = Math.max(2, 60 * n / peak) + "px";
        b.title = "code " + code + ": " + n.toLocaleString() + " numbers";
        bars.appendChild(b);
      }
      h.appendChild(bars);
      const labels = el("div", "whist-labels");
      labels.appendChild(el("span", "", entries[0][0]));
      labels.appendChild(el("span", "", entries[entries.length - 1][0]));
      h.appendChild(labels);
      p.appendChild(h);
    }
    if (st.code_levels) {
      p.appendChild(el("div", "note",
        "Each number in this table is stored as one of " + st.code_levels + " levels plus a scale " +
        "for every 32 or 256 numbers. That is how " + fmtBytes(st.n_bytes) + " holds " +
        st.n_weights.toLocaleString() + " numbers at " + st.bits_per_weight + " bits each."));
    }
  }
  return p;
}

/* ---- decision ---- */
function viewDecision(view, tr) {
  const steps = tr && tr.steps ? tr.steps : null;
  if (!steps || !steps.length) {
    emptyPanel(view, "The decision, token by token",
      "Each generated token is one decision: a full vocabulary of candidates, a set of " +
      "filters, one draw, one winner. Run a prompt to record them.",
      { offerRun: true });
    return;
  }

  const sel = Math.min(state.step || 0, steps.length - 1);

  // 1. the output, as a strip you can click
  const top = el("div", "panel");
  top.innerHTML = "<h3>The output <span class='sub'>click a token to open its decision</span></h3>";
  const outStrip = el("div", "outstrip");
  steps.forEach((st, i) => {
    const b = el("button", "outchip" + (i === sel ? " on" : ""));
    b.textContent = (st.chosen && st.chosen.text !== undefined) ? st.chosen.text : "?";
    b.title = "step " + st.step + " · p=" + fmtPct(st.chosen && st.chosen.prob) +
      " · entropy " + (st.sampling && st.sampling.entropy_bits !== undefined ? st.sampling.entropy_bits.toFixed(2) : "?") + " bits";
    b.onclick = () => { state.step = i; renderView(); };
    outStrip.appendChild(b);
  });
  top.appendChild(outStrip);
  view.appendChild(top);

  // the model is a next-token predictor; make that a game
  const game = el("div", "panel game");
  game.innerHTML = "<h3>Guess the next token <span class='sub'>the model chose one of these five - " +
    "can you pick the same one?</span></h3>";
  if (!G.options.length || G.step !== sel) {
    const start = el("button", "btn btn-primary btn-sm", "Play on step " + sel);
    start.onclick = () => startGuess(sel, steps);
    game.appendChild(start);
    if (G.total) game.appendChild(el("span", "score", "score " + G.right + " / " + G.total));
  } else {
    const opts = el("div", "goptions");
    G.options.forEach((o, i) => {
      const b = el("button", "gopt");
      b.textContent = o.text;
      if (G.answered) {
        if (o.chosen) b.classList.add("right");
        else if (i === G.picked) b.classList.add("wrong");
        b.disabled = true;
        const p = el("span", "gprob", fmtPct(o.prob));
        b.appendChild(p);
      }
      b.onclick = () => answerGuess(i);
      opts.appendChild(b);
    });
    game.appendChild(opts);
    if (G.answered) {
      const verdict = el("div", "verdict");
      const pickedOpt = G.options[G.picked];
      const winnerOpt = G.options.find(o => o.chosen);
      const hit = !!(pickedOpt && pickedOpt.chosen);
      verdict.className = "verdict " + (hit ? "good" : "bad");
      verdict.textContent = hit
        ? "Right - that was the model's choice. It gave it " + fmtPct(pickedOpt.prob) + "."
        : "It picked " + JSON.stringify(winnerOpt ? winnerOpt.text : "?") +
          " at " + fmtPct(winnerOpt ? winnerOpt.prob : null) + ".";
      game.appendChild(verdict);
      const next = el("button", "btn btn-sm", "Next round");
      next.onclick = () => startGuess(Math.floor(Math.random() * steps.length), steps);
      const row = el("div", "empty-actions");
      row.appendChild(next);
      row.appendChild(el("span", "score", "score " + G.right + " / " + G.total));
      game.appendChild(row);
    }
  }
  view.appendChild(game);

  const s = steps[sel];
  const grid = el("div", "decgrid");

  // 2. the candidates
  const candPanel = el("div", "panel");
  const chosenText = s.chosen ? JSON.stringify(s.chosen.text) : "?";
  candPanel.innerHTML = "<h3>Step " + s.step + " · chose <span class='chosen-inline'>" +
    esc(chosenText) + "</span> <span class='sub'>p=" + fmtPct(s.chosen && s.chosen.prob) +
    " · position " + s.position + "</span></h3>";
  const maxP = Math.max(...s.candidates.map(c => c.prob || 0), 0.0001);
  const cands = el("div", "cands big");
  for (const c of s.candidates) {
    const row = el("div", "cand" + (c.chosen ? " chosen" : "") + (c.kept === false ? " dropped" : ""));
    const ct = el("div", "ctext", JSON.stringify(c.text));
    ct.title = "id " + c.id + (c.logit !== undefined ? " · logit " + c.logit : "");
    const track = el("div", "bar-track");
    const fill = el("div", "bar-fill");
    fill.style.width = Math.max(1.5, 100 * (c.prob || 0) / maxP) + "%";
    track.appendChild(fill);
    const pct = el("div", "cp", fmtPct(c.prob));
    row.appendChild(ct); row.appendChild(track); row.appendChild(pct);
    cands.appendChild(row);
  }
  candPanel.appendChild(cands);
  candPanel.appendChild(el("div", "note",
    "Bars are relative to the most likely candidate here. " +
    (s.sampling && s.sampling.method === "greedy"
      ? "Temperature is 0, so the top candidate won outright."
      : "Greyed rows were removed by the filters before the draw.")));
  grid.appendChild(candPanel);

  // 3. how it got there
  const side = el("div", "panel");
  side.innerHTML = "<h3>From 50,000 candidates to one</h3>";
  const sm = s.sampling || {};
  const greedy = sm.method === "greedy";
  const stages = greedy
    ? [
        ["vocabulary", sm.vocab_size || 0, "every possible next token"],
        ["argmax", 1, "temperature 0: the largest logit wins, no filters run"],
        ["chosen", 1, "no randomness"],
      ]
    : [
        ["vocabulary", sm.vocab_size || 0, "every possible next token"],
        ["after top-k", sm.kept_after_top_k || sm.vocab_size || 0, "the k most likely"],
        ["after top-p", sm.kept_after_top_p || sm.kept_after_top_k || 0, "the smallest set summing to p"],
        ["chosen", 1, "one draw from what survived"],
      ];
  const funnel = el("div", "funnel");
  const fmax = Math.max(...stages.map(x => x[1]), 1);
  for (const [label, count, why] of stages) {
    const row = el("div", "fstage");
    const w = Math.max(4, 100 * Math.log10(Math.max(count, 1) + 1) / Math.log10(fmax + 1));
    row.innerHTML = "<span class='flabel'>" + esc(label) + "</span>" +
      "<span class='fbar' style='width:" + w + "%'></span>" +
      "<span class='fcount'>" + (count ? count.toLocaleString() : "-") + "</span>" +
      "<span class='fwhy dim'>" + esc(why) + "</span>";
    funnel.appendChild(row);
  }
  side.appendChild(funnel);

  const facts = el("div", "wstats");
  const add = (k, v) => {
    const c = el("div", "kv");
    c.appendChild(el("span", "k", k));
    c.appendChild(el("span", "v", v));
    facts.appendChild(c);
  };
  add("temperature", String(sm.temperature ?? "-"));
  add("top-k", String(sm.top_k ?? 0) === "0" ? "off" : String(sm.top_k));
  add("top-p", String(sm.top_p ?? 1));
  if (sm.rng_draw !== undefined && sm.rng_draw !== null) add("rng draw", sm.rng_draw.toFixed(4));
  if (sm.entropy_bits !== undefined) add("entropy", sm.entropy_bits.toFixed(2) + " bits");
  if (sm.mass_kept) add("mass kept", (sm.mass_kept * 100).toFixed(1) + "%");
  if (s.duration_ms) add("latency", s.duration_ms.toFixed(1) + " ms");
  if (s.kv_bytes) add("kv cache", fmtBytes(s.kv_bytes));
  side.appendChild(facts);
  if (sm.notes && sm.notes.length) {
    for (const note of sm.notes) side.appendChild(el("div", "note", note));
  }
  grid.appendChild(side);
  view.appendChild(grid);

  // 4. how sure it was, across the whole run
  if (steps.length > 1) {
    const cp = el("div", "panel");
    cp.style.marginTop = "12px";
    cp.innerHTML = "<h3>Confidence across the run <span class='sub'>entropy per step; lower is more decided</span></h3>";
    cp.appendChild(entropyChart(steps, sel));
    view.appendChild(cp);
  }
}

function entropyChart(steps, sel) {
  const W = 900, H = 120, pad = 24;
  const vals = steps.map(s => (s.sampling && s.sampling.entropy_bits) || 0);
  const maxV = Math.max(...vals, 0.001);
  const n = vals.length;
  const x = i => pad + (W - pad * 2) * (n === 1 ? 0.5 : i / (n - 1));
  const y = v => H - pad - (H - pad * 2) * (v / maxV);
  let d = "";
  vals.forEach((v, i) => { d += (i ? "L" : "M") + x(i).toFixed(1) + "," + y(v).toFixed(1); });
  const area = d + " L" + x(n - 1).toFixed(1) + "," + (H - pad) + " L" + x(0).toFixed(1) + "," + (H - pad) + " Z";
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 " + W + " " + H);
  svg.setAttribute("width", "100%");
  svg.innerHTML =
    '<defs><linearGradient id="entg" x1="0" y1="0" x2="0" y2="1">' +
    '<stop offset="0%" stop-color="var(--cyan)" stop-opacity="0.35"/>' +
    '<stop offset="100%" stop-color="var(--cyan)" stop-opacity="0"/></linearGradient></defs>' +
    '<path d="' + area + '" fill="url(#entg)"/>' +
    '<path d="' + d + '" fill="none" stroke="var(--cyan)" stroke-width="2"/>' +
    '<line x1="' + pad + '" y1="' + (H - pad) + '" x2="' + (W - pad) + '" y2="' + (H - pad) + '" stroke="var(--line)"/>' +
    '<circle cx="' + x(sel).toFixed(1) + '" cy="' + y(vals[sel]).toFixed(1) + '" r="4" fill="var(--green)"/>' +
    '<text x="' + pad + '" y="14" fill="var(--dim)" font-size="10" font-family="ui-monospace">' +
    maxV.toFixed(2) + ' bits</text>' +
    '<text x="' + (W - pad - 60) + '" y="' + (H - 6) + '" fill="var(--dim)" font-size="10" font-family="ui-monospace">step</text>';
  return svg;
}

/* ---- memory ---- */
function viewMemory(view, tr) {
  const card = (state.card && state.card.card) || {};
  const mem = tr && tr.memory ? tr.memory : null;

  const p = el("div", "panel");
  p.innerHTML = "<h3>Where the memory goes</h3>";
  if (!mem) {
    p.appendChild(el("div", "note",
      "Run a prompt to measure memory at the real sequence length, or open the model card for the theoretical numbers."));
    view.appendChild(p);
    const slot = el("div", "mem-est-slot");
    view.appendChild(slot);
    renderMemoryEstimate(slot);
    return;
  }

  if (mem.remote) {
    p.appendChild(el("div", "note", "This model runs on someone else's machine. Its weights, KV cache and activations are not observable from here."));
    view.appendChild(p);
    return;
  }

  const pools = mem.pools || [];
  const total = mem.total_bytes || 1;
  const bars = el("div");
  for (const pool of pools) {
    const row = el("div");
    row.style.margin = "8px 0";
    const label = el("div");
    label.style.display = "flex";
    label.style.justifyContent = "space-between";
    label.style.fontSize = "12px";
    label.innerHTML = "<span>" + esc(pool.name) + ' <span class="dim">' + esc(pool.detail || "") + "</span></span>" +
      "<span class='mono'>" + fmtBytes(pool.bytes) + " · " + pool.pct.toFixed(1) + "%</span>";
    const track = el("div", "bar-track");
    track.style.height = "10px";
    const fill = el("div", "bar-fill");
    fill.style.width = Math.max(0.5, 100 * pool.bytes / total) + "%";
    fill.style.background = { weights: "#38e1ff", "kv cache": "#a78bfa", activations: "#fbbf24", overhead: "#4b5563" }[pool.name] || "#666";
    track.appendChild(fill);
    row.appendChild(label); row.appendChild(track);
    bars.appendChild(row);
  }
  p.appendChild(bars);
  view.appendChild(p);

  if (mem.formula) {
    const fp = el("div", "panel");
    fp.style.marginTop = "14px";
    fp.innerHTML = "<h3>The KV cache, as arithmetic</h3>";
    const f = el("div", "formula", mem.formula);
    fp.appendChild(f);
    fp.appendChild(el("div", "note",
      "Every generated token appends one key and one value vector per KV head, per layer. " +
      "That is why the cache grows linearly while the weights stay flat."));
    view.appendChild(fp);
  }

  if (mem.per_layer_kv && mem.per_layer_kv.length) {
    const lp = el("div", "panel");
    lp.style.marginTop = "14px";
    lp.innerHTML = "<h3>Per layer</h3>";
    const t = el("table", "data");
    const hr = el("tr");
    for (const [k, cls] of [["layer", ""], ["keys", "num"], ["values", "num"], ["shape", ""]]) hr.appendChild(el("th", cls, k));
    t.appendChild(hr);
    for (const L of mem.per_layer_kv) {
      const r = el("tr");
      r.appendChild(el("td", "", String(L.layer)));
      r.appendChild(el("td", "num", fmtBytes(L.k_bytes)));
      r.appendChild(el("td", "num", fmtBytes(L.v_bytes)));
      r.appendChild(el("td", "", "[" + (L.shape || []).join(" × ") + "]"));
      t.appendChild(r);
    }
    lp.appendChild(t);
    view.appendChild(lp);
  }

  const np = el("div", "panel");
  np.style.marginTop = "14px";
  np.innerHTML = "<h3>Notes</h3>";
  for (const note of (mem.notes || [])) np.appendChild(el("div", "note", note));
  view.appendChild(np);
}

async function renderMemoryEstimate(slot) {
  if (!state.model) return;
  const reqId = (state._memReqId = (state._memReqId || 0) + 1);
  const modelId = state.model;
  try {
    const mem = await api("/api/memory?model=" + encodeURIComponent(modelId));
    if (reqId !== state._memReqId || modelId !== state.model || state.tab !== "memory" || !slot.isConnected) return;
    const p = el("div", "panel");
    p.style.marginTop = "14px";
    p.innerHTML = "<h3>At " + mem.seq_len.toLocaleString() + " tokens <span class='sub'>computed from the architecture</span></h3>";
    p.appendChild(el("div", "formula", mem.formula || ""));
    const t = el("table", "data");
    for (const [k, v] of [
      ["weights", fmtBytes(mem.weights_bytes)],
      ["kv cache", fmtBytes(mem.kv_bytes)],
      ["total", fmtBytes(mem.total_bytes)],
      ["per extra token", fmtBytes(mem.kv_bytes_per_token)],
      ["kv cache at full context", (mem.human && mem.human.kv_at_ctx) || "-"],
    ]) {
      const r = el("tr");
      r.appendChild(el("td", "", k));
      r.appendChild(el("td", "num", v));
      t.appendChild(r);
    }
    p.appendChild(t);
    slot.innerHTML = "";
    slot.appendChild(p);
  } catch (e) { /* nothing to show */ }
}

/* ---- ledger ---- */
function viewLedger(view, tr) {
  if (!tr) {
    emptyPanel(view, "Raw ledger", "Every recorded field, nothing hidden. Run a prompt to record a trace ledger.", { offerRun: true });
    return;
  }
  const p = el("div", "panel");
  p.innerHTML = "<h3>Raw ledger <span class='sub'>every recorded field, nothing hidden</span></h3>";
  const json = JSON.stringify(tr, null, 2);
  const pre = el("pre");
  pre.className = "formula";
  pre.style.maxHeight = "60vh";
  pre.style.overflow = "auto";
  pre.textContent = json;
  p.appendChild(pre);
  const btn = el("button", "btn", "Download trace JSON");
  btn.onclick = () => {
    const blob = new Blob([json], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "nayan-trace-" + (tr.id || "run") + ".json";
    a.click();
  };
  p.appendChild(btn);
  view.appendChild(p);
}

/* --------------------------------------------------------------- drawer */
async function searchHF() {
  const q = $("#dl-query").value.trim();
  if (!q) return;
  $("#dl-results").innerHTML = '<div class="hint">searching…</div>';
  try {
    const data = await api("/api/search?q=" + encodeURIComponent(q) + "&gguf_only=false");
    const box = $("#dl-results");
    box.innerHTML = "";
    if (!data.results.length) box.innerHTML = '<div class="hint">nothing found</div>';
    for (const r of data.results) {
      const d = el("div", "dl-item");
      d.innerHTML = '<div class="dl-id">' + esc(r.id) + "</div>" +
        '<div class="dl-meta"><span>↓ ' + (r.downloads || 0).toLocaleString() + "</span>" +
        "<span>♥ " + (r.likes || 0) + "</span>" + (r.gguf ? "<span>gguf</span>" : "") + "</div>";
      const b1 = el("button", "btn btn-sm", "Download (GGUF)");
      b1.onclick = () => startHF(r.id, true);
      const b2 = el("button", "btn btn-sm", "Full weights");
      b2.onclick = () => startHF(r.id, false);
      b2.style.marginLeft = "6px";
      d.appendChild(b1); d.appendChild(b2);
      box.appendChild(d);
    }
  } catch (e) {
    $("#dl-results").innerHTML = '<div class="hint">' + esc(e.message) + "</div>";
  }
}

async function startHF(repo, ggufOnly) {
  try {
    const job = await api("/api/downloads/hf", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ repo, gguf_only: ggufOnly }),
    });
    pollJobs(job.id);
  } catch (e) { toast(e.message); }
}

async function startOllama() {
  const name = $("#dl-ollama").value.trim();
  if (!name) return;
  try {
    const job = await api("/api/downloads/ollama", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    });
    pollJobs(job.id);
  } catch (e) { toast(e.message); }
}

let pollTimer = null;
function pollJobs() {
  clearTimeout(pollTimer);
  api("/api/downloads").then(data => {
    const box = $("#dl-jobs");
    box.innerHTML = "";
    let active = false;
    for (const j of data.jobs) {
      if (j.status === "running" || j.status === "queued") active = true;
      const d = el("div", "job");
      d.innerHTML = '<div class="job-head"><span>' + esc(j.target) + "</span><span>" + esc(j.status) + "</span></div>" +
        '<div class="bar-track" style="margin:5px 0"><div class="bar-fill" style="width:' + j.pct +
        '%;background:var(--cyan)"></div></div>' +
        '<div class="hint">' + esc(j.message) + " · " + fmtBytes(j.bytes_done) +
        (j.bytes_total ? " / " + fmtBytes(j.bytes_total) : "") + "</div>";
      box.appendChild(d);
    }
    if (active) pollTimer = setTimeout(pollJobs, 1200);
    else loadModels();
  }).catch(() => {});
}

/* ------------------------------------------------------------------ wire */
function wire() {
  document.querySelectorAll("#tabs .tab").forEach(b => b.onclick = () => setTab(b.dataset.tab));
  $("#btn-run").onclick = runPrompt;
  $("#btn-stop").onclick = () => { if (state.abort) state.abort.abort(); };
  $("#prompt").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); runPrompt(); }
  });
  $("#btn-rescan").onclick = () => { loadModels().then(() => toast("scan complete")); };
  $("#model-select").onchange = (e) => selectModel(e.target.value);
  $("#btn-download").onclick = () => { $("#drawer").hidden = false; };
  $("#drawer-close").onclick = () => { $("#drawer").hidden = true; };
  $("#dl-search").onclick = searchHF;
  $("#dl-query").addEventListener("keydown", e => { if (e.key === "Enter") searchHF(); });
  $("#dl-ollama-btn").onclick = startOllama;
  $("#btn-theme").onclick = toggleTheme;
  $("#btn-glossary").onclick = () => {
    $("#glossary").hidden = false;
    renderGlossary("");
    setTimeout(() => { const i = $("#glossary-search"); if (i) i.focus(); }, 50);
  };
  $("#glossary-close").onclick = () => { $("#glossary").hidden = true; };
  $("#glossary-search").oninput = (e) => renderGlossary(e.target.value);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { $("#drawer").hidden = true; $("#glossary").hidden = true; hideTip(); }
  });
}

/* theme: remembered, and applied before the first paint */
function applyTheme(name) {
  document.documentElement.setAttribute("data-theme", name);
  try { localStorage.setItem("nayan-theme", name); } catch (e) {}
  const b = document.getElementById("btn-theme");
  if (b) b.textContent = name === "light" ? "◑" : "◐";
}
function toggleTheme() {
  const now = document.documentElement.getAttribute("data-theme") === "light" ? "dark" : "light";
  applyTheme(now);
}
(function initOnboarding() {
  try { state.onboarded = localStorage.getItem("nayan-onboarded") === "1"; } catch (e) {}
})();

(function initTheme() {
  let saved = "dark";
  try { saved = localStorage.getItem("nayan-theme") || "dark"; } catch (e) {}
  applyTheme(saved);
})();

boot();
