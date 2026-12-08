<p align="center">
  <img src="assets/banner.svg" alt="Bradley Custom Harness — Model-Agnostic Agentic Harness & Multi-Agent Crews" width="100%" />
</p>

<h1 align="center">bradley-custom-harness</h1>

<p align="center">
  <strong>A minimal, model-agnostic Python agent harness — powering a global coding CLI (<code>bradley-code</code>), a multi-agent CSV-to-Web-App crew (<code>bch-crew</code>), and a lightweight REPL (<code>bch</code>).</strong>
</p>

<p align="center">
  Built from scratch on top of <a href="https://github.com/BerriAI/litellm">LiteLLM</a> to demystify how modern coding &amp; multi-agent harnesses (Claude Code, Codex, etc.) actually work under the hood.
</p>

---

## Why This Exists

An LLM by itself is a stateless `text → text` function. A **harness** is the deterministic control loop, toolset, permission boundary, retry shield, and verification layer wrapped around the model that turns it into a reliable agent.

This repo puts **one shared core harness** (`harness.py` + `tools.py`) under **three distinct tools**:

| Command | Module | What It Does |
| :--- | :--- | :--- |
| **`bradley-code`** | `code_cli.py` + `code_crew.py` | Global terminal coding agent (interactive REPL + **Coder → Test Gate → Reviewer + Security** crew + dynamic read-only **`spawn_subagent`** + comedic color-cycling spinner). |
| **`bch-crew`** / `./run_crew.sh` | `crew_cli.py` + `crew.py` | Drop any CSV and watch a **PM + Data Scientist + Designer + QA Reviewer** crew run a discovery meeting, pick their own product format, analyze the data, and ship a standalone offline `index.html`. |
| **`bch`** | `cli.py` | Minimal single-agent terminal REPL with streaming, `/tools`, `/clear`, and live `/model` switching. |

---

## Architecture at a Glance

```text
                    ┌──────────────────────────────────────────┐
                    │       CORE HARNESS (harness.py)          │
                    │  • Multi-step tool-calling for-loop      │
                    │  • Streaming + auto-retry (stream→sync)  │
                    │  • Message history + crash rollback      │
                    └────────────────────┬─────────────────────┘
                                         │
                    ┌────────────────────▼─────────────────────┐
                    │      SHARED TOOLS (tools.py)             │
                    │  list · glob · grep · read · write ·     │
                    │  edit · run_command · unified diffs ·    │
                    │  workspace sandboxing · 12k truncation   │
                    └───────┬──────────────────────────┬───────┘
                            │                          │
            ┌───────────────▼──────────┐   ┌───────────▼────────────────┐
            │      bradley-code        │   │         bch-crew           │
            │  Interactive Coding CLI  │   │   CSV → Standalone Web App │
            │  • Coder + spawn_subagent│   │  1. PM ↔ DS Discovery      │
            │  • Deterministic tests   │   │  2. DS → analyze.py + JSON │
            │  • Read-only Reviewer    │   │  3. Designer → index.html  │
            │  • Read-only Security    │   │  4. node --check + QA Loop │
            └──────────────────────────┘   └────────────────────────────┘
```

---

## Quickstart

### 1. Install & Configure API Keys

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
```

Create a `.env` file in the repo root with whichever provider key you use via LiteLLM (e.g. OpenRouter, OpenAI, Anthropic, or Gemini):

```env
OPENROUTER_API_KEY=sk-or-...
```

Optional — expose `bradley-code` globally on your `PATH` so you can run it from **any** directory:

```bash
mkdir -p ~/.local/bin
ln -sf "$(pwd)/.venv/bin/bradley-code" ~/.local/bin/bradley-code
```

---

### 2. Run `bradley-code` (Coding Agent + Security/Review Crew)

```bash
cd /path/to/any-project
bradley-code
```

Inside the interactive REPL:
- Type normally to code directly with the **Coder** agent (with colored diff previews at `[y/N/a(ll)]` and strict workspace path sandboxing).
- **`/crew <task>`** — runs the full **Coder → Test Gate → Code Reviewer + Security/Bugs Auditor → Fix Loop**.
- **`/review`** — unleashes read-only **Reviewer + Security** agents on your current `git diff`.
- **`/test <cmd>`** — sets/runs a deterministic test command (e.g. `/test pytest` or `/test python3 -m unittest`).
- **`/diff`** · **`/model <name>`** · **`/tools`** · **`/clear`** · **`/help`**

The Coder also has a dynamic **`spawn_subagent`** tool (`researcher`, `reviewer`, `security`) that runs in a fresh, strictly read-only `Harness` with zero recursion so noisy multi-file digging never pollutes the main context.

**One-shot CLI usage:**

```bash
# Run full Coder -> Tests -> Reviewer + Security crew
bradley-code "add input validation and unit tests" --test-cmd "pytest"

# Audit your current git diff only
bradley-code --review

# Mix models per role
bradley-code --coder-model openrouter/openai/gpt-5-mini \
  --reviewer-model openrouter/mistralai/mistral-large-4-0 \
  --security-model openrouter/deepseek/deepseek-v3.2
```

---

### 3. Run `bch-crew` (CSV → Interactive Web Product)

Drop any CSV and let the 4-agent crew inspect the raw data, debate what product makes sense (Explorer, Anomaly Hunter, Clustering Studio, Report, or Predictor—no forced ML), crunch real numbers in Python, and ship a self-contained `index.html`:

```bash
./run_crew.sh path/to/your_data.csv
```

Or resume an interrupted run from any stage without repeating earlier work:

```bash
./run_crew.sh --resume runs/<run_folder>         # resume from Stage 2+
./run_crew.sh --resume-design runs/<run_folder>  # resume from Stage 3+
./run_crew.sh --resume-review runs/<run_folder>  # run Stage 4 QA loop only
```

Every run creates an isolated folder in `runs/<timestamp>_<dataset>/` containing `spec.md`, `meeting_transcript.md`, `analyze.py`, `analysis.md`, `model.json`, `index.html` (with real JSON injected inline so it opens directly over `file://`), `review_notes.md`, and `trace.jsonl`.

---

## Development & Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

### Repo Layout

```text
bradley_custom_harness/
├── harness.py      # Core LiteLLM loop, streaming, retries, rollback, wait hooks
├── tools.py        # list/glob/grep/read/write/edit/shell + sandboxing + diff previews
├── cli.py          # `bch` — minimal single-agent REPL
├── crew.py         # `bch-crew` — PM/DS/Designer/Reviewer CSV-to-app orchestrator
├── crew_cli.py     # CLI entrypoint for bch-crew
├── code_crew.py    # `bradley-code` — Coder/Reviewer/Security + spawn_subagent
└── code_cli.py     # Global CLI REPL + colored diffs + comedic ThinkingSpinner
tests/
├── test_harness.py
├── test_crew.py
└── test_code_crew.py
```
