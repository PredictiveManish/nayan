/* nayan gateway console — runs, routing, models. No framework, no build step. */
const state = { view: "runs", gw: null, runs: [], openRun: null, openCall: null };

const $ = (s, r = document) => r.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, c => (
  { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function token() {
  const m = document.querySelector('meta[name="nayan-token"]');
  return m ? m.getAttribute("content") : "";
}
async function api(path, opts = {}) {
  const headers = Object.assign({ "X-Nayan-Token": token() }, opts.headers || {});
  const res = await fetch(path, Object.assign({}, opts, { headers }));
  if (!res.ok) throw new Error((await res.text()).slice(0, 300));
  return res.json();
}
function toast(msg, ms = 5000) {
  const t = $("#toast"); t.textContent = msg; t.hidden = false;
  clearTimeout(toast._t); toast._t = setTimeout(() => { t.hidden = true; }, ms);
}

/* ---- status strip -------------------------------------------------- */
function renderStatus() {
  const g = state.gw, el = $("#status");
  el.className = "gw-status" + (g && g.enabled ? "" : " gw-off");
  if (!g) { el.textContent = "connecting…"; return; }
  if (!g.enabled) {
    el.innerHTML = "<div><div class='k'>gateway</div>off — restart with " +
      "<code>nayan watch --gateway</code></div>";
    return;
  }
  const base = location.origin + "/v1";
  el.innerHTML =
    "<div><div class='k'>base_url</div><code>" + esc(base) + "</code></div>" +
    "<div><div class='k'>api key</div><code id='gwkey'>" + esc(g.key) + "</code></div>" +
    "<div><div class='k'>models</div><code>" + g.models.length + "</code></div>" +
    "<div><div class='k'>capture</div><code>" + (g.capture_bodies ? "bodies" : "metadata only") + "</code></div>" +
    "<button class='btn btn-ghost btn-sm' id='copykey'>copy key</button>";
  const c = $("#copykey");
  if (c) c.onclick = () => {
    navigator.clipboard?.writeText(g.key);
    toast("gateway key copied — send it as the API key");
  };
}

/* ---- runs ----------------------------------------------------------- */
async function loadRuns() {
  state.runs = (await api("/api/runs")).runs || [];
}
function renderRuns() {
  const v = $("#view");
  if (!state.runs.length) {
    v.innerHTML = "<div class='empty'>No calls yet. Point an agent at the gateway:<br><br>" +
      "<code>OPENAI_BASE_URL=" + esc(location.origin) + "/v1</code><br>" +
      "<code>OPENAI_API_KEY=&lt;the key above&gt;</code><br><br>" +
      "Send <code>X-Nayan-Task: coding</code> to match a routing rule, " +
      "and <code>X-Nayan-Run: my-run</code> to group calls into one execution.</div>";
    return;
  }
  v.innerHTML = "";
  for (const r of state.runs) {
    const b = document.createElement("button");
    b.className = "run-row";
    b.innerHTML =
      "<div><div class='rid'>" + esc(r.id) + "</div>" +
      "<div class='rmeta'>" + esc(r.models.join(", ") || "—") + "</div></div>" +
      "<div class='rnum'>" + r.calls + "</div>" +
      "<div class='rnum'>" + r.tokens + "</div>" +
      "<div class='rnum'>" + (r.errors ? "<span class='pill err'>" + r.errors + " err</span>" : "") +
      (r.tools_unconfirmed ? "<span class='pill fb'>" + r.tools_unconfirmed + " unconfirmed</span>" : "") +
      (r.fallback_calls ? "<span class='pill fb'>" + r.fallback_calls + " fallback</span>" : "") + "</div>";
    b.onclick = () => openRun(r.id);
    v.appendChild(b);
  }
}

async function openRun(id) {
  const run = await api("/api/runs/" + encodeURIComponent(id));
  const tl = await api("/api/runs/" + encodeURIComponent(id) + "/timeline").catch(() => ({ items: [] }));
  state.openRun = run;
  const v = $("#view");
  v.innerHTML = "<button class='btn btn-ghost btn-sm' id='back'>← all runs</button>" +
    "<h3 style='margin:12px 0 10px'>" + esc(run.id) +
    " <span class='sub'>" + run.calls.length + " calls · " +
    (tl.items || []).length + " events" +
    (run.tools_requested ? " · tools " + run.tools_requested + " requested · " +
       (run.tools_confirmed || 0) + " executed · " + (run.tools_observed || 0) + " observed · " +
       (run.tools_unconfirmed || 0) + " unconfirmed" : "") +
    (run.finished ? "" : " · not finished") + "</span></h3>";
  $("#back").onclick = () => { state.openRun = null; render(); };

  const banner = fallbackBanner(run);
  if (banner) v.appendChild(banner);

  // the chronological view: one line per thing that happened
  const strip = document.createElement("div");
  strip.className = "tl";
  for (const it of (tl.items || [])) {
    const row = document.createElement("div");
    row.className = "tl-row" + (it.kind === "call" ? " tl-call" : "");
    const type = it.type || "model_call";
    const src = it.source === "reported" ? "<span class='pill tool'>reported</span>" : "";
    const dur = it.duration_ms ? Math.round(it.duration_ms) + " ms" : "";
    const when = new Date((it.at || 0) * 1000).toLocaleTimeString();
    row.innerHTML = "<span class='tl-t'>" + esc(when) + "</span>" +
      "<span class='tl-type'>" + esc(type) + "</span>" +
      "<span class='tl-m'>" + esc(it.model || it.tool || "") + "</span>" + src +
      "<span class='tl-d'>" + dur + "</span>";
    strip.appendChild(row);
  }
  v.appendChild(strip);
  v.appendChild(el("h4", "tl-h", "calls"));

  run.calls.forEach((c, i) => {
    const d = c.decision || {};
    const card = document.createElement("div");
    card.className = "call";
    const err = c.error ? "<span class='pill err'>error</span>" : "";
    const fb = c.fallback_used ? "<span class='pill fb'>fell back to " + esc(c.fallback_used) + "</span>" : "";
    const tc = (c.response?.tool_calls || []).length;
    const tool = tc ? "<span class='pill tool'>" + tc + " tool call" + (tc > 1 ? "s" : "") + "</span>" : "";
    card.innerHTML =
      "<div class='call-h'>" +
        "<span class='n'>" + (i + 1) + "</span>" +
        "<span class='model'>" + esc(d.model || "?") + "</span>" +
        "<span class='why'>" + esc(d.explanation || "") + "</span>" +
        err + fb + tool +
        "<span class='ms'>" + Math.round(c.latency_ms) + " ms</span>" +
      "</div>" +
      "<div class='call-b'>" +
        "<h4>request</h4><pre>" + esc(previewRequest(c)) + "</pre>" +
        "<h4>response</h4><pre>" + esc(previewResponse(c)) + "</pre>" +
        "<h4>routing</h4><pre>" + esc(JSON.stringify(d, null, 2)) + "</pre>" +
        "<div class='call-actions'>" +
          "<button class='btn btn-sm act-replay'>replay &amp; compare</button>" +
          "<button class='btn btn-sm act-case'>save as regression case</button>" +
          "<button class='btn btn-sm act-invest'>investigate internals</button>" +
        "</div>" +
        "<div class='call-out'></div>" +
      "</div>";
    card.querySelector(".call-h").onclick = () => card.classList.toggle("open");
    const out = card.querySelector(".call-out");

    card.querySelector(".act-replay").onclick = async () => {
      out.innerHTML = "<div class='empty'>replaying…</div>";
      try {
        const r = await api(`/api/runs/${encodeURIComponent(run.id)}/calls/${encodeURIComponent(c.id)}/replay`, { method: "POST" });
        out.innerHTML = "<h4>replay</h4><pre>" +
          esc("identical: " + r.identical +
              "\n\noriginal:\n" + r.original.text +
              "\n\nreplayed:\n" + r.replayed.text +
              "\n\n" + r.note) + "</pre>";
      } catch (e) { out.innerHTML = "<div class='empty err'>" + esc(e.message) + "</div>"; }
    };

    card.querySelector(".act-case").onclick = async () => {
      try {
        const c2 = await api("/api/regressions", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ run_id: run.id, call_id: c.id, name: c.id }),
        });
        out.innerHTML = "<h4>regression case</h4><pre>" + esc("saved " + c2.id +
          "\nrun it from the Regressions tab, or: POST /api/regressions/" + c2.id + "/run") + "</pre>";
      } catch (e) { out.innerHTML = "<div class='empty err'>" + esc(e.message) + "</div>"; }
    };

    card.querySelector(".act-invest").onclick = async () => {
      const model = prompt("Which model should run this prompt?\n\n" +
        "hf:... runs the original weights (only if the call itself was served by nayan).\n" +
        "Anything else is a clearly-labelled reproduction.",
        "hf:HuggingFaceTB/SmolLM2-135M-Instruct");
      if (!model) return;
      out.innerHTML = "<div class='empty'>running the model…</div>";
      try {
        const r = await api(`/api/runs/${encodeURIComponent(run.id)}/calls/${encodeURIComponent(c.id)}/investigate`,
          { method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model, max_new_tokens: 16 }) });
        const rec = r.record;
        out.innerHTML = "<h4>investigation (" + esc(rec.kind) + ")</h4><pre>" +
          esc("REPRODUCTION — a new inference over the same prompt, not the internals\n" +
              "of the original execution.\n\n" + JSON.stringify(rec.differences, null, 2) + "\n\n" +
              (rec.trace_stored ? "trace: " + rec.trace_id
                                : "trace NOT stored: " + (rec.storage_error || "no storage hook")) +
              "\nprompt sent:\n" + rec.prompt.slice(0, 400)) + "</pre>";
        if (rec.trace_stored) {
          const b = el("button", "btn btn-ghost btn-sm", "open the full trace");
          b.onclick = () => { location.href = "/#trace=" + encodeURIComponent(rec.trace_id); };
          out.appendChild(b);
        }
      } catch (e) { out.innerHTML = "<div class='empty err'>" + esc(e.message) + "</div>"; }
    };
    v.appendChild(card);
  });
}

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
}

function fmtDur(sec) {
  sec = Math.max(0, Math.round(sec || 0));
  if (sec < 60) return sec + "s";
  const m = Math.floor(sec / 60);
  return m + "m " + (sec % 60) + "s";
}

function fallbackBanner(run) {
  if (!run.fallback_calls) return null;
  const b = el("div", "fb-banner");
  const served = (run.fallback_models || []).join(", ") || "the fallback";
  const wanted = (run.fallback_intended || []).join(", ") || "the chosen model";
  b.innerHTML =
    "<b>\u26a0 Fallback used</b>" +
    "<span>" + run.fallback_calls + " of " + run.calls.length +
    " calls were answered by <code>" + esc(served) + "</code> instead of <code>" +
    esc(wanted) + "</code>. " +
    (run.on_fallback
      ? "The agent was still on it when the run ended."
      : "It recovered afterwards.") +
    " Time on the wrong model: <b>" + esc(fmtDur(run.fallback_seconds)) + "</b>.</span>";
  return b;
}

function previewRequest(c) {
  const r = c.request || {};
  if (r.captured === false) return "body not captured (" + r.messages + " messages, " + r.chars + " chars)";
  const msgs = r.messages || [];
  return msgs.map(m => (m.role || "?") + ": " + (m.content || "")).join("\n\n").slice(0, 2000);
}
function previewResponse(c) {
  const r = c.response || {};
  if (r.captured === false) return "body not captured (" + r.chars + " chars)";
  let out = r.text || "";
  if ((r.tool_calls || []).length) out += "\n\ntool calls:\n" + JSON.stringify(r.tool_calls, null, 2);
  if (r.usage) out += "\n\nusage: " + JSON.stringify(r.usage);
  return (out || "—").slice(0, 2000);
}

/* ---- routing -------------------------------------------------------- */
function renderRouting() {
  const g = state.gw, v = $("#view");
  const p = g.policy || { rules: [], default: "", fallback: "" };
  v.innerHTML =
    "<h3>Routing policy <span class='sub'>which model answers what, and why</span></h3>" +
    "<div class='gw-form'>" +
      "<label>default model<input id='r-default' value='" + esc(p.default) + "' placeholder='alias'></label>" +
      "<label>fallback<input id='r-fallback' value='" + esc(p.fallback) + "' placeholder='alias or blank'></label>" +
      "<button class='btn btn-primary btn-sm' id='save-defaults'>save</button>" +
    "</div>" +
    "<h3 style='margin-top:18px'>Rules <span class='sub'>lower priority wins</span></h3>" +
    "<div class='gw-form'>" +
      "<label>task<input id='r-task' placeholder='coding'></label>" +
      "<label>model<input id='r-model' placeholder='alias'></label>" +
      "<label>priority<input id='r-prio' type='number' value='100' style='width:80px'></label>" +
      "<button class='btn btn-sm' id='add-rule'>add rule</button>" +
    "</div>";
  const t = document.createElement("table");
  t.className = "gw-t";
  t.innerHTML = "<tr><th>task</th><th>model</th><th>priority</th><th>enabled</th><th></th></tr>";
  for (const r of (p.rules || []).sort((a, b) => a.priority - b.priority)) {
    const tr = document.createElement("tr");
    tr.innerHTML = "<td class='mono'>" + esc(r.task) + "</td><td class='mono'>" + esc(r.model) +
      "</td><td class='mono'>" + r.priority + "</td><td>" + (r.enabled ? "yes" : "no") +
      "</td><td><button class='btn btn-ghost btn-sm'>remove</button></td>";
    tr.querySelector("button").onclick = async () => {
      await api("/api/routing/" + encodeURIComponent(r.task), { method: "DELETE" });
      await refresh(); render();
    };
    t.appendChild(tr);
  }
  v.appendChild(t);
  if (!(p.rules || []).length) {
    const e = document.createElement("div");
    e.className = "empty";
    e.textContent = "No rules yet. Without one, every request uses the default model.";
    v.appendChild(e);
  }

  $("#save-defaults").onclick = async () => {
    await api("/api/routing", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ default: $("#r-default").value.trim(),
                             fallback: $("#r-fallback").value.trim() }),
    });
    await refresh(); render(); toast("routing saved");
  };
  $("#add-rule").onclick = async () => {
    const task = $("#r-task").value.trim(), model = $("#r-model").value.trim();
    if (!task || !model) { toast("task and model are both required"); return; }
    await api("/api/routing", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ task, model, priority: +$("#r-prio").value || 100 }),
    });
    await refresh(); render(); toast("rule added");
  };
}

/* ---- models --------------------------------------------------------- */
function renderModels() {
  const g = state.gw, v = $("#view");
  v.innerHTML =
    "<h3>Endpoints <span class='sub'>what the gateway may call</span></h3>" +
    "<div class='gw-form'>" +
      "<label>alias<input id='m-alias' placeholder='qwen'></label>" +
      "<label>model<input id='m-model' placeholder='qwen3:4b'></label>" +
      "<label>base_url<input id='m-url' placeholder='http://localhost:11434/v1' size='30'></label>" +
      "<label>provider<select id='m-prov'><option>ollama</option><option>vllm</option>" +
        "<option>openai</option><option>transformers</option></select></label>" +
      "<label>key env var<input id='m-env' placeholder='OPENAI_API_KEY' size='16'></label>" +
      "<button class='btn btn-primary btn-sm' id='add-model'>add</button>" +
    "</div>";
  const t = document.createElement("table");
  t.className = "gw-t";
  t.innerHTML = "<tr><th>alias</th><th>model</th><th>base_url</th><th>provider</th><th>key</th><th></th></tr>";
  for (const m of g.models || []) {
    const tr = document.createElement("tr");
    tr.innerHTML = "<td class='mono'>" + esc(m.alias) + "</td><td class='mono'>" + esc(m.model) +
      "</td><td class='mono'>" + esc(m.base_url) + "</td><td>" + esc(m.provider) +
      "</td><td>" + (m.api_key_env ? (m.key_configured ? "set" : "missing") : "—") +
      "</td><td><button class='btn btn-ghost btn-sm probe'>test</button> " +
      "<button class='btn btn-ghost btn-sm rm'>remove</button></td>";
    tr.querySelector(".probe").onclick = async () => {
      const r = await api("/api/registry/probe/" + encodeURIComponent(m.alias));
      toast(r.ok ? `${m.alias}: ok, ${r.latency_ms} ms` : `${m.alias}: ${r.error} — ${r.hint || ""}`, 8000);
    };
    tr.querySelector(".rm").onclick = async () => {
      await api("/api/registry/models/" + encodeURIComponent(m.alias), { method: "DELETE" });
      await refresh(); render();
    };
    t.appendChild(tr);
  }
  v.appendChild(t);
  if (!(g.models || []).length) {
    const e = document.createElement("div");
    e.className = "empty";
    e.textContent = "No endpoints yet. Ollama is the easy one: base_url http://localhost:11434/v1, " +
      "provider ollama, model the tag you pulled.";
    v.appendChild(e);
  }
  $("#add-model").onclick = async () => {
    const body = {
      alias: $("#m-alias").value.trim(), model: $("#m-model").value.trim(),
      base_url: $("#m-url").value.trim(), provider: $("#m-prov").value,
      api_key_env: $("#m-env").value.trim(),
    };
    if (!body.alias || !body.model || !body.base_url) { toast("alias, model and base_url are required"); return; }
    try {
      await api("/api/registry/models", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
      });
      await refresh(); render(); toast("endpoint added");
    } catch (e) { toast(e.message); }
  };
}

/* ---- regressions ---------------------------------------------------- */
async function renderRegressions() {
  const v = $("#view");
  const { cases } = await api("/api/regressions");
  v.innerHTML =
    "<h3>Regression cases <span class='sub'>a saved request and the answer it must " +
    "still produce — self-contained, so it outlives the run it came from</span></h3>";
  if (!cases.length) {
    const e = document.createElement("div");
    e.className = "empty";
    e.textContent = "No cases yet. Open a run, expand a call, and press " +
      "\u201csave as regression case\u201d.";
    v.appendChild(e);
    return;
  }
  const t = document.createElement("table");
  t.className = "gw-t";
  t.innerHTML = "<tr><th>name</th><th>model</th><th>saved</th><th>compare</th><th></th></tr>";
  for (const c of cases) {
    const tr = document.createElement("tr");
    const when = new Date((c.created_at || 0) * 1000).toLocaleString();
    const cmp = (c.comparison || {}).text || "exact";
    tr.innerHTML = "<td class='mono'>" + esc(c.name) + "<div class='rmeta'>" + esc(c.id) + "</div></td>" +
      "<td class='mono'>" + esc(c.model_alias) + "</td>" +
      "<td class='mono'>" + esc(when) + "</td>" +
      "<td class='mono'>" + esc(cmp) + "</td>" +
      "<td><button class='btn btn-sm run'>run</button> " +
      "<button class='btn btn-ghost btn-sm del'>delete</button></td>";
    const out = document.createElement("tr");
    out.innerHTML = "<td colspan='5' class='case-out'></td>";
    tr.querySelector(".run").onclick = async () => {
      const cell = out.querySelector(".case-out");
      cell.innerHTML = "<span class='dim'>running…</span>";
      try {
        const r = await api("/api/regressions/" + encodeURIComponent(c.id) + "/run", { method: "POST" });
        cell.innerHTML =
          "<div class='verdict " + (r.pass ? "good" : "bad") + "'>" +
            (r.pass ? "pass" : "fail — " + esc(r.differences.join("; "))) + "</div>" +
          "<pre>" + esc("expected:\n" + (r.expected.text || "(empty)") +
                        "\n\nactual:\n" + (r.actual.text || "(empty)") +
                        "\n\nfinish: " + r.actual.finish_reason +
                        " · " + Math.round(r.latency_ms) + " ms · served by " + r.model) + "</pre>";
      } catch (e) {
        cell.innerHTML = "<div class='verdict bad'>could not run: " + esc(e.message) + "</div>";
      }
    };
    tr.querySelector(".del").onclick = async () => {
      await api("/api/regressions/" + encodeURIComponent(c.id), { method: "DELETE" });
      render();
    };
    t.appendChild(tr);
    t.appendChild(out);
  }
  v.appendChild(t);
}

/* ---- shell ---------------------------------------------------------- */
function render() {
  renderStatus();
  document.querySelectorAll(".tab").forEach(t =>
    t.classList.toggle("active", t.dataset.view === state.view));
  if (state.openRun) return;
  if (state.view === "runs") renderRuns();
  else if (state.view === "routing") renderRouting();
  else if (state.view === "regressions") renderRegressions();
  else renderModels();
}

async function refresh() {
  state.gw = await api("/api/gateway");
  await loadRuns();
}

document.querySelectorAll(".tab").forEach(t => {
  t.onclick = () => { state.view = t.dataset.view; state.openRun = null; render(); };
});

const THEMES = ["dark", "light"];
function toggleTheme() {
  const cur = document.documentElement.dataset.theme || "dark";
  const next = cur === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("nayan-theme", next); } catch (e) {}
}
(function initTheme() {
  let saved = "dark";
  try { saved = localStorage.getItem("nayan-theme") || "dark"; } catch (e) {}
  document.documentElement.dataset.theme = saved;
})();

$("#btn-theme").onclick = toggleTheme;

(async function boot() {
  $("#stamp").textContent = "nayan gateway · " + new Date().toISOString().slice(0, 16).replace("T", " ");
  try { await refresh(); render(); }
  catch (e) { $("#view").innerHTML = "<div class='empty'>" + esc(e.message) + "</div>"; }
  setInterval(async () => {           // the console is a live view of a running gateway
    try { await refresh(); if (!state.openRun) render(); } catch (e) {}
  }, 5000);
})();
