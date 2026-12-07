# Install

Three ways in. Pick the one that matches you.

---

## 1. You don't want to touch a terminal

**Download the file for your computer from the [Releases](../../releases) page and
double-click it.**

| your computer | file |
|---|---|
| Windows | `nayan-windows-x64.exe` |
| macOS (Apple silicon) | `nayan-macos-arm64` |
| Linux | `nayan-linux-x64` |

Your browser opens at `http://127.0.0.1:8765`. Close the black window to stop it.

- **macOS** will refuse to open it the first time. Go to *System Settings →
  Privacy & Security*, scroll down, and click **Open Anyway**.
- **Linux**: `chmod +x nayan-linux-x64` once, then run it.
- **Windows** may show a SmartScreen warning: *More info → Run anyway*. It is not
  signed, and signing costs money per year.

You still need a model to look at. The dashboard offers a **257 MB starter** on
first run, or it will pick up anything you already have in Ollama.

---

## 2. You have Python and don't mind one command

```bash
pip install nayan-llm
nayan serve
```

Or from a clone, with the full layer view:

```bash
git clone https://github.com/predictivemanish/nayan
cd nayan
./start-nayan.sh        # macOS/Linux
start-nayan.bat         # Windows
```

Those two scripts do the same as route 1 by hand: make a virtual environment,
install into it, and open the browser. Double-click them.

**Python 3.10 or newer.** On Windows, tick *Add Python to PATH* when installing.

### The full layer view

Attention, the residual stream and the logit lens need the model's weights in
process, which needs PyTorch:

```bash
pip install 'nayan-llm[deep]'
```

That is a ~200 MB download. Without it everything else still works: tokens,
memory, the weights inside the file, the decision view and Ollama models.

---

## 3. You want to run the code from source

```bash
git clone https://github.com/predictivemanish/nayan
cd nayan
pip install -e '.[deep,dev]'
pytest -q
nayan serve
```

---

## Getting a model

Nayan does not ship models. Three ways to get one:

```bash
# anything you already pulled with Ollama
ollama pull qwen3:4b

# a small model whose weights nayan can open layer by layer
nayan download hf HuggingFaceTB/SmolLM2-135M-Instruct

# a 4-bit file, if you only want to read and measure it
nayan download hf bartowski/Qwen2.5-7B-Instruct-GGUF --quant q4_k_m
```

Then `nayan scan` lists everything it can find.

---

## If something goes wrong

| what you see | what it means |
|---|---|
| `No module named 'nayan'` | the install did not complete — run the launcher again, or `pip install -e .` in the project folder |
| `No Ollama server answered` | start Ollama (`ollama serve`) or pick a `hf:` model instead |
| `No API key for …` | that cloud provider needs its environment variable set |
| the page is blank | open `http://127.0.0.1:8765` directly; check the terminal for a traceback |
| `nayan` is not recognised (Windows) | Python was installed without *Add to PATH* — reinstall Python and tick the box |
