"""nayan.cli -- the whole platform from a terminal.

nayan scan                       what models do I have?
nayan tokenize llama3.2 "hi"     how does this model see text?
nayan memory llama3.2            where do the bytes go?
nayan run llama3.2 "why sky?"    one inference, every step explained
nayan watch                      open the dashboard
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from . import __version__, config as cfg, discovery, downloads
from .backends import (
    BackendError,
    RunParams,
    backend_for,
    capabilities_table,
    list_backends,
    open_backend,
)
from .gguf import read_gguf, read_tokenizer
from .memory import from_card, human

app = typer.Typer(
    add_completion=False, help="See every number inside a language model.", no_args_is_help=True
)
console = Console()

MODEL_HELP = (
    "Model id: ollama:llama3.2:3b, hf:org/name, gguf:/path/model.gguf, cloud:openai:gpt-4o-mini"
)


def _version(value: bool) -> None:
    if value:
        console.print(f"nayan {__version__}")
        raise typer.Exit()


@app.callback()
def _root(
    version: bool = typer.Option(False, "--version", callback=_version, is_eager=True),
) -> None:
    """nayan: read a language model's mind, numerically."""


# ---------------------------------------------------------------------------
# discovery
# ---------------------------------------------------------------------------
@app.command()
def scan(
    json_out: bool = typer.Option(False, "--json", help="machine-readable output"),
    servers: bool = typer.Option(True, help="also probe running inference servers"),
) -> None:
    """Find every model already on this machine."""
    data = discovery.scan_all(include_servers=servers)
    if json_out:
        console.print_json(json.dumps(data))
        return

    wide = console.width >= 100
    table = Table(title="Models on this machine", show_lines=False, expand=False)
    table.add_column("id", style="cyan", no_wrap=True)
    if wide:
        table.add_column("arch")
        table.add_column("params", justify="right")
        table.add_column("layers", justify="right")
        table.add_column("ctx", justify="right")
    table.add_column("size", justify="right")
    table.add_column("lens", style="magenta")
    for m in data["models"]:
        lens = "deep" if m["deep"] else ("ollama" if "ollama" in m["backends"] else "file")
        row = [m["id"]]
        if wide:
            row += [
                m["architecture"] or "?",
                m["params_human"],
                str(m["n_layers"] or "?"),
                str(m["context_length"] or "?"),
            ]
        row += [m["size_human"], lens]
        table.add_row(*row)
    if data["models"]:
        console.print(table)
    else:
        console.print(
            "[yellow]No models found.[/] Try [bold]nayan download ollama llama3.2:3b[/] "
            "or point nayan at a folder: [bold]nayan scan --help[/]"
        )
    t = data["totals"]
    console.print(
        f"\n[bold]{t['count']}[/] models, [bold]{t['human']}[/] on disk, "
        f"[bold]{t['deep_capable']}[/] with full layer access."
    )
    for s in data["servers"]:
        console.print(f"  server  [green]{s['kind']}[/] at {s['url']}")
    for e in data["errors"]:
        console.print(f"  [red]{e}[/]")


@app.command("backends")
def backends_cmd() -> None:
    """Which lenses are usable right now."""
    for b in list_backends(probe=True):
        mark = "[green]ready[/]" if b["available"] else "[red]unavailable[/]"
        console.print(f"{b['kind']:<22} {mark}  {b['label']}")
        if not b["available"] and b.get("reason"):
            console.print(f"    [dim]{b['reason']}[/]")


# ---------------------------------------------------------------------------
# tokenize
# ---------------------------------------------------------------------------
@app.command()
def tokenize(
    model: str = typer.Argument(..., help=MODEL_HELP),
    text: str = typer.Argument(..., help="text to tokenise"),
) -> None:
    """How this model sees your text: ids, pieces, bytes."""
    be = open_backend(backend_for(model))
    try:
        toks = be.tokenize(model, text)
    except BackendError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1)
    table = Table(
        title=f"{len(toks)} tokens  ({len(text)} chars, "
        f"{len(text) / max(len(toks), 1):.2f} chars/token)"
    )
    table.add_column("#", justify="right", style="dim")
    table.add_column("id", justify="right", style="cyan")
    table.add_column("piece", style="green")
    table.add_column("text")
    table.add_column("bytes", justify="right", style="dim")
    for t in toks:
        table.add_row(str(t.index), str(t.id), repr(t.piece), repr(t.text), str(t.n_bytes))
    console.print(table)


# ---------------------------------------------------------------------------
# memory
# ---------------------------------------------------------------------------
@app.command()
def memory(
    model: str = typer.Argument(..., help=MODEL_HELP),
    tokens: int = typer.Option(0, help="context length to measure; 0 = model maximum"),
    kv_dtype: str = typer.Option("fp16", help="fp16, fp32 or q8_0"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Where the memory goes: weights, KV cache, activations."""
    card = _load_card(model)
    seq = tokens or int(card.get("context_length") or 4096)
    rep = from_card(card, seq, kv_dtype)
    if json_out:
        console.print_json(json.dumps(rep.to_dict()))
        return

    table = Table(title=f"Memory at {seq} tokens")
    table.add_column("pool")
    table.add_column("bytes", justify="right")
    table.add_column("share", justify="right")
    table.add_column("what")
    for p in rep.pools():
        table.add_row(p.name, human(p.bytes), f"{p.pct:.1f}%", p.detail)
    table.add_row("[bold]total[/]", f"[bold]{human(rep.total_bytes)}[/]", "100%", "")
    console.print(table)

    console.print(Panel(Text(rep.formula, style="cyan"), title="KV cache formula"))
    console.print(f"One more token costs [bold]{human(rep.kv_bytes_per_token)}[/] of KV cache.")
    if card.get("context_length"):
        full = from_card(card, int(card["context_length"]), kv_dtype)
        console.print(
            f"Filling the {card['context_length']}-token context would cost "
            f"[bold]{human(full.kv_bytes)}[/] of KV cache on top of the weights."
        )
    for note in rep.notes:
        console.print(f"[dim]- {note}[/]")


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
@app.command()
def run(
    model: str = typer.Argument(..., help=MODEL_HELP),
    prompt: str = typer.Argument(..., help="the prompt"),
    max_tokens: int = typer.Option(
        0, "--tokens", "-n", help="0 (default) = generate until the model stops"
    ),
    temperature: float = typer.Option(0.0, "--temp", "-t"),
    top_p: float = typer.Option(1.0, "--top-p"),
    seed: Optional[int] = typer.Option(None, "--seed"),
    raw: bool = typer.Option(False, "--raw", help="skip the chat template"),
    save: Optional[Path] = typer.Option(None, "--save", help="write the full trace to a JSON file"),
    show_layers: bool = typer.Option(
        False, "--layers", help="print the logit lens for every layer"
    ),
) -> None:
    """Run one inference and explain every decision it made."""
    be = open_backend(backend_for(model))
    params = RunParams(
        max_new_tokens=max_tokens, temperature=temperature, top_p=top_p, seed=seed, raw_prompt=raw
    )
    try:
        with console.status("running..."):
            trace = be.run(model, prompt, params)
    except BackendError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1)

    console.print(Panel(Text(trace.narrative(), style="white"), title="what happened"))

    if trace.steps:
        table = Table(title="the decision at each step")
        table.add_column("#", justify="right", style="dim")
        table.add_column("token", style="green")
        table.add_column("p(chosen)", justify="right")
        table.add_column("runner-up")
        table.add_column("p", justify="right", style="dim")
        table.add_column("entropy", justify="right", style="dim")
        for s in trace.steps:
            others = [c for c in s.candidates if not c.chosen]
            top = others[0] if others else None
            ent = (
                f"{s.sampling.entropy_bits:.2f} bits"
                if s.sampling and s.sampling.entropy_bits
                else ""
            )
            table.add_row(
                str(s.step),
                repr(s.chosen.text) if s.chosen else "",
                f"{s.chosen.prob:.1%}" if s.chosen and s.chosen.prob else "?",
                repr(top.text) if top else "",
                f"{top.prob:.1%}" if top and top.prob else "",
                ent,
            )
        console.print(table)

    if show_layers and trace.prefill.layers:
        table = Table(title="logit lens: what each layer alone would predict")
        table.add_column("layer", justify="right", style="dim")
        table.add_column("|hidden|", justify="right")
        table.add_column("attention entropy", justify="right")
        table.add_column("would say", style="green")
        table.add_column("p", justify="right")
        for layer in trace.prefill.layers:
            top = layer.logit_lens[0] if layer.logit_lens else None
            table.add_row(
                str(layer.layer),
                f"{layer.hidden_norm:.1f}" if layer.hidden_norm else "",
                f"{layer.attn_entropy_bits:.2f}" if layer.attn_entropy_bits else "",
                str(top["id"]) if top else "",
                f"{top['prob']:.1%}" if top else "",
            )
        console.print(table)

    reason = (trace.timing or {}).get("stop_reason")
    if reason:
        why = {
            "eos": "the model emitted its end token",
            "context": "the context window is full",
            "max_tokens": "you hit the --tokens ceiling",
            "cancelled": "stopped",
        }.get(reason, reason)
        console.print(f"[dim]stopped: {why}[/]")

    if trace.memory:
        h = trace.memory.get("human", {})
        console.print(f"[dim]weights {h.get('weights')} + kv {h.get('kv')} = {h.get('total')}[/]")
    for note in trace.notes:
        console.print(f"[dim]- {note}[/]")

    if save:
        save.write_text(trace.to_json(indent=2), encoding="utf-8")
        console.print(f"[green]trace saved to {save}[/]")


# ---------------------------------------------------------------------------
# weights
# ---------------------------------------------------------------------------
@app.command()
def weights(
    model: str = typer.Argument(..., help="gguf:/path/model.gguf or ollama:llama3.2:3b"),
    tensor: Optional[str] = typer.Option(None, "--tensor", "-t", help="table to open"),
    list_tables: bool = typer.Option(False, "--list", "-l", help="list every table"),
    rows: int = typer.Option(6, "--rows", "-r"),
    cols: int = typer.Option(8, "--cols", "-c"),
    codes: bool = typer.Option(False, "--codes", help="show the stored codes, not the numbers"),
    tail: bool = typer.Option(False, "--tail", help="read the far corner of the table"),
    token_id: Optional[int] = typer.Option(
        None, "--token", help="decode one token's embedding row"
    ),
) -> None:
    """Read the numbers inside the file, decoded from their quantisation."""
    from .weights import WeightsFile, describe_tensor

    path = _weights_path(model)
    with WeightsFile(path) as wf:
        m = wf.map()
        t = m["totals"]
        console.print(
            f"[bold]{m['name']}[/]  {m['architecture']}  "
            f"{t['tensor_count']} tables, {t['weights'] / 1e9:.2f}B weights, "
            f"{t['bits_per_weight']} bits/weight"
        )

        if list_tables:
            table = Table(title="every table in the file")
            table.add_column("name", style="cyan", no_wrap=True)
            table.add_column("role")
            table.add_column("stored as")
            table.add_column("shape", justify="right")
            table.add_column("weights", justify="right")
            table.add_column("bytes", justify="right")
            for layer in m["layers"]:
                for e in layer["tensors"]:
                    table.add_row(
                        e["name"],
                        e["role"],
                        e["dtype"],
                        " x ".join(str(d) for d in reversed(e["shape"])),
                        f"{e['weights']:,}",
                        human(e["bytes"]),
                    )
            for e in m["way_in"] + m["way_out"]:
                table.add_row(
                    e["name"],
                    e["role"],
                    e["dtype"],
                    " x ".join(str(d) for d in reversed(e["shape"])),
                    f"{e['weights']:,}",
                    human(e["bytes"]),
                )
            console.print(table)
            return

        if token_id is not None:
            names = [x.name for x in wf.tensors() if "token_embd" in x.name]
            if not names:
                console.print("[red]no token embedding table in this file[/]")
                raise typer.Exit(1)
            vec = wf.vector(names[0], token_id, limit=32)
            text = "?"
            try:
                from .gguf import read_tokenizer

                text = repr(read_tokenizer(path).decode([token_id]))
            except Exception:
                pass
            console.print(f"[bold]token {token_id}[/] {text} -> first 32 of {len(vec)} dimensions:")
            console.print("  " + "  ".join(f"{v:+.4f}" for v in vec))
            return

        name = tensor
        if name is None:
            name = m["layers"][0]["tensors"][0]["name"] if m["layers"] else m["way_in"][0]["name"]
            console.print(f"[dim]no --tensor given, opening {name}[/]")

        win = wf.read(name, nrows=rows, ncols=cols, tail=tail)
        console.print(
            Panel(
                Text(describe_tensor(name, win.cols), style="white"),
                title=f"{name}  ·  {win.dtype}  ·  {win.rows:,} x {win.cols:,}",
            )
        )
        if win.values is None:
            console.print(f"[yellow]{win.note}[/]")
            return

        grid = win.codes if codes and win.codes else win.values
        table = Table(show_header=True, header_style="dim")
        table.add_column("", justify="right", style="dim")
        for c in win.col_ids:
            table.add_column(str(c), justify="right")
        for rid, row in zip(win.row_ids, grid):
            cells = [str(v) if codes else f"{v:+.4f}" for v in row]
            table.add_row(str(rid), *cells)
        console.print(table)
        if tail:
            console.print("[dim]far corner of the table[/]")

        st = wf.stats(name)
        console.print(
            f"[dim]{st['dtype']}: {st['bits_per_weight']} bits/weight, "
            f"range {st['min']:+.4f}..{st['max']:+.4f}, mean {st['mean']:+.5f}, "
            f"std {st['std']:.4f}, {st['zero_fraction'] * 100:.1f}% exact zeros[/]"
        )
        if st.get("histogram"):
            total = sum(st["histogram"].values())
            bars = "".join(
                "▁▂▃▄▅▆▇█"[min(7, int(8 * v / max(1, max(st["histogram"].values()))))]
                for _, v in sorted(st["histogram"].items(), key=lambda kv: int(kv[0]))
            )
            console.print(f"[dim]code histogram ({st['code_levels']} levels): {bars}[/]")


def _weights_path(model: str) -> str:
    if model.startswith("gguf:"):
        return model[len("gguf:") :]
    if model.startswith("ollama:"):
        blob = discovery.ollama_blob_for(model.split(":", 1)[1])
        if blob is None:
            console.print("[red]the GGUF blob for this model is not on disk[/]")
            raise typer.Exit(1)
        return str(blob)
    console.print("[red]weights are readable for gguf: and ollama: models[/]")
    raise typer.Exit(1)


# ---------------------------------------------------------------------------
# download / search
# ---------------------------------------------------------------------------
download_app = typer.Typer(help="Fetch a model from the Hub or Ollama.", no_args_is_help=True)
app.add_typer(download_app, name="download")


@download_app.command("hf")
def download_hf(
    repo: str = typer.Argument(..., help="org/name on the Hugging Face Hub"),
    quant: str = typer.Option("q4_k_m", "--quant", help="which GGUF quant to prefer"),
    full: bool = typer.Option(False, "--full", help="download every weight file, not one GGUF"),
) -> None:
    """Download a model from the Hugging Face Hub."""
    job = downloads.download_hf(repo, quant=quant, prefer_gguf=not full)
    _watch(job)


@download_app.command("ollama")
def download_ollama(name: str = typer.Argument(..., help="e.g. llama3.2:3b")) -> None:
    """Pull a model through Ollama."""
    job = downloads.download_ollama(name)
    _watch(job)


def _watch(job) -> None:
    last = ""
    with console.status("starting...") as status:
        while job.status in ("queued", "running"):
            line = f"{job.message}  {job.pct:.0f}%  {human(job.bytes_done)}"
            if line != last:
                status.update(line)
                last = line
            import time

            time.sleep(0.4)
    if job.status == "done":
        console.print(f"[green]done[/] {job.path or job.target}")
    else:
        console.print(f"[red]{job.status}[/] {job.message}")
        raise typer.Exit(1)


@app.command()
def search(
    query: str = typer.Argument(..., help="what to look for"),
    gguf_only: bool = typer.Option(False, "--gguf", help="only repos with GGUF files"),
    limit: int = typer.Option(15, "--limit"),
) -> None:
    """Search the Hugging Face Hub for models."""
    try:
        results = downloads.search_hf(query, limit=limit, gguf_only=gguf_only)
    except Exception as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1)
    table = Table(title=f"Hugging Face: {query}")
    table.add_column("id", style="cyan")
    table.add_column("downloads", justify="right")
    table.add_column("likes", justify="right")
    table.add_column("gguf", justify="center")
    table.add_column("updated", style="dim")
    for r in results:
        table.add_row(
            r["id"],
            f"{r['downloads'] or 0:,}",
            f"{r['likes'] or 0}",
            "yes" if r["gguf"] else "",
            r["updated"],
        )
    console.print(table)
    console.print("[dim]install with: nayan download hf <id> --quant q4_k_m[/]")


# ---------------------------------------------------------------------------
# providers
# ---------------------------------------------------------------------------
providers_app = typer.Typer(help="Cloud endpoints you can analyse.", no_args_is_help=True)
app.add_typer(providers_app, name="providers")


@providers_app.command("list")
def providers_list() -> None:
    """Show configured providers and whether their key is present."""
    table = Table(title="providers")
    table.add_column("name", style="cyan")
    table.add_column("base url")
    table.add_column("key env var")
    table.add_column("status")
    for p in cfg.masked_providers():
        status = (
            "[green]key set[/]"
            if p["configured"]
            else ("[dim]local, no key needed[/]" if p["local"] else "[yellow]no key[/]")
        )
        table.add_row(p["name"], p["base_url"], p["api_key_env"] or "-", status)
    console.print(table)
    console.print("[dim]keys are read from environment variables; nayan never stores them.[/]")


@providers_app.command("add")
def providers_add(
    name: str = typer.Argument(...),
    base_url: str = typer.Argument(..., help="e.g. https://api.example.com/v1"),
    api_key_env: str = typer.Option("", help="environment variable holding the key"),
) -> None:
    """Add any OpenAI-compatible endpoint."""
    cfg.add_provider(name, base_url, api_key_env)
    console.print(f"[green]added[/] {name} -> {base_url}")


# ---------------------------------------------------------------------------
# watch
# ---------------------------------------------------------------------------
@app.command()
def watch(
    host: str = typer.Option("127.0.0.1", help="bind address"),
    port: int = typer.Option(8765, help="port"),
    open_browser: bool = typer.Option(True, "--open/--no-open"),
    gateway: bool = typer.Option(False, "--gateway",
                                 help="also accept OpenAI-compatible calls from agents"),
) -> None:
    """Start the dashboard."""
    from .server import main

    main(host=host, port=port, open_browser=open_browser, gateway=gateway)


# the old name still works, quietly, so nothing already typed breaks
app.command(name="serve", hidden=True)(watch)


@app.command()
def patch(
    model: str = typer.Option(..., "--model", help="a Hugging Face model: hf:org/name"),
    clean: str = typer.Option(..., "--clean", help="the prompt that works"),
    corrupted: str = typer.Option(..., "--corrupted", help="the prompt that does not"),
    layer: int = typer.Option(..., "--layer", help="decoder layer to patch"),
    target: str = typer.Option(..., "--target", help="the token whose probability is tracked"),
    position: int = typer.Option(None, "--position", help="token index to patch (default: last)"),
) -> None:
    """Activation patching: does this layer and position carry the answer?

    Runs the model three times: clean prompt, corrupted prompt, and the corrupted
    prompt with the clean vector written in at one layer and position. The
    recovery score is (patched - corrupted) / (clean - corrupted).
    """
    from .interp import ExperimentStore, activation_patch

    try:
        res = activation_patch(model, clean, corrupted, layer, target, position)
    except Exception as exc:                              # noqa: BLE001
        console.print(f"[red]{type(exc).__name__}: {exc}[/red]")
        raise typer.Exit(1) from exc

    ExperimentStore().add(res)

    table = Table(title="activation patching", show_header=False)
    table.add_column("k", style="dim")
    table.add_column("v")
    table.add_row("model", model)
    table.add_row("layer / position", f"{res.layer} / {res.position} of {res.n_layers} layers")
    table.add_row("target token", f"{res.target_token!r} (id {res.target_id})")
    table.add_row("clean probability", f"{res.clean_prob:.4f}")
    table.add_row("corrupted probability", f"{res.corrupted_prob:.4f}")
    table.add_row("patched probability", f"{res.patched_prob:.4f}")
    rec = "not meaningful (clean does not beat corrupted)" if res.recovery is None \
        else f"{res.recovery:.3f}"
    table.add_row("recovery", rec)
    console.print(table)
    console.print("[dim]recovery is evidence about one site, not a proof. saved as "
                  f"{res.id} in ~/.nayan/experiments.json[/dim]")


@app.command()
def capabilities() -> None:
    """What each backend can and cannot see."""
    rows = capabilities_table()
    table = Table(title="what each backend can observe")
    table.add_column("feature", style="cyan")
    for col in ("transformers", "ollama", "cloud"):
        table.add_column(col, justify="center")
    for r in rows:
        table.add_row(r["feature"], _mark(r["transformers"]), _mark(r["ollama"]), _mark(r["cloud"]))
    console.print(table)


def _mark(v) -> str:
    if v is True:
        return "[green]yes[/]"
    if v is False:
        return "[red]no[/]"
    return f"[yellow]{v}[/]"


# ---------------------------------------------------------------------------
def _load_card(model: str) -> dict:
    if model.startswith("gguf:"):
        card, _ = read_gguf(model.split(":", 1)[1], with_tokenizer=False)
        return card.to_dict()
    if model.startswith("ollama:"):
        blob = discovery.ollama_blob_for(model.split(":", 1)[1])
        if blob is None:
            console.print("[red]model blob not found on disk[/]")
            raise typer.Exit(1)
        card, _ = read_gguf(blob, with_tokenizer=False)
        return card.to_dict()
    be = open_backend(backend_for(model))
    return be.describe(model)


def _ensure_utf8_stdio() -> None:
    """Avoid UnicodeEncodeError on Windows cp1252 consoles when printing tokens."""
    for stream in (sys.stdout, sys.stderr):
        enc = getattr(stream, "encoding", None) or ""
        if enc.lower().replace("-", "") != "utf8" and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def main() -> None:
    _ensure_utf8_stdio()
    app()


if __name__ == "__main__":
    main()
