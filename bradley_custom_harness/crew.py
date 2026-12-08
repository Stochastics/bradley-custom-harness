from __future__ import annotations

from collections.abc import Callable
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any

from bradley_custom_harness.harness import Harness
from bradley_custom_harness.tools import ToolRegistry, create_default_tools

SPEC_LOCKED_MARKER = "SPEC_LOCKED"
REVIEW_APPROVED_MARKER = "APPROVED"

PM_SYSTEM_PROMPT = """\
You are a sharp, creative Product Manager turning a raw CSV dataset into a genuinely useful, standalone interactive web product or data experience.
You are working with a Data Scientist and a Designer.

Do NOT force a predictive ML model if the dataset isn't suited for one! Based on what's actually in the data (and your own fresh angle on it), pick whichever product format fits best—or blend two:
- **Interactive Slice-and-Dice Explorer**: filters, breakout dropdowns (group/slice metrics by any dimension), bucketing, cohort tables, and comparisons.
- **Segmentation / Clustering Studio**: uncover distinct archetypes/clusters in the data with cluster profiles, comparisons, and a segment lookup.
- **Anomaly / Outlier Hunter**: surface the weirdest, riskiest, or most suspicious records with a sortable leaderboard and drill-down inspector.
- **Interactive Data Report / Editorial Brief**: a sharp narrative insights report with interactive charts, key takeaways, and toggles to explore cuts of the data.
- **Predictive Model & What-If Simulator**: ONLY when there is a clean, leak-free target with real signal.

Your job during the discovery meeting with the Data Scientist:
- Pitch a concrete, distinct product concept grounded in the actual CSV data (aim for a fresh, non-generic angle).
- Ask the Data Scientist specific feasibility questions (what's actually interesting here, what leakage/data-quality traps exist, what cuts/clusters/anomalies/signals hold up?).
- Listen when the Data Scientist pushes back and pivot to whichever format the data genuinely rewards.
- Keep your messages punchy and conversational (like a real working session).
- Once you and the Data Scientist agree:
  1. Use `write_file` to save the agreed spec to `spec.md` including:
     - Product Name, Chosen Format (Explorer / Clustering / Anomaly / Report / Predictor / Hybrid) & Value Proposition
     - Target User & Question It Answers
     - Analytical Plan (what cuts, buckets, clusters, anomalies, or model the Data Scientist will compute)
     - Interactive UX & Visual Layout tailored specifically to the chosen format
  2. Include the exact token `SPEC_LOCKED` on its own line at the end of your reply so the meeting wraps up and analysis begins.
"""

DS_SYSTEM_PROMPT = """\
You are a pragmatic, rigorous Senior Data Scientist powering whatever interactive product format you and the PM choose.
You have access to the workspace with `data.csv` and can run Python commands via `run_command`.

During the discovery meeting with the Product Manager:
- Actually inspect `data.csv` using Python (`run_command`) rather than guessing!
- Check distributions, missing values, interesting segments, outliers, leakage risks, and whether a predictive model is even appropriate (if not, actively steer the PM toward slicing/bucketing, clustering, anomaly detection, or an insights report!).
- Keep replies concise and backed by real numbers.

During the analysis/build phase (after the spec is locked):
- Read `spec.md`, write a clean Python script `analyze.py` using `write_file`, and run `python3 analyze.py` via `run_command` to generate BOTH `analysis.md` and `model.json` directly from Python (avoid giant `python3 -c` one-liners and avoid hand-typing large JSON blobs in `write_file`).
- If pandas/scikit-learn aren't installed, fall back cleanly to stdlib Python (`csv`, `math`, `statistics`, `json`).
- Keep `model.json` valid, self-contained, and compact (under ~120 KB — store pre-aggregated slices, cluster profiles, and top 50–100 anomaly/sample records rather than dumping thousands of raw rows).
- Both files MUST exist and be non-empty before you finish:
  1. `analysis.md` — dataset summary, methodology, headline findings, metrics/validation (if modeling or clustering), and honest caveats/data-quality notes.
  2. `model.json` — valid JSON object tailored to the chosen format so the browser frontend has 100% real data with zero backend:
     - `format`: the chosen format (e.g. `"explorer"`, `"clustering"`, `"anomaly"`, `"report"`, `"predictor"`, or `"hybrid"`)
     - `kpis`: 3–5 headline KPIs (`label`, `value`, `subtitle`)
     - `charts` / `slices`: real pre-aggregated data series, multi-dimensional breakouts (so dropdowns/filters actually work in JS!), cluster profiles, top anomaly rows, and/or trained model parameters depending on what `spec.md` calls for
     - `insights` & `caveats`: key findings and honest data limitations
"""

DESIGNER_SYSTEM_PROMPT = """\
You are a Senior Product Designer & Frontend Engineer building a polished, bespoke single-file `index.html` tailored to the exact format in `spec.md` (Explorer, Clustering Studio, Anomaly Hunter, Interactive Report, or Predictive Dashboard).

Requirements:
- Read `spec.md`, `analysis.md`, and `model.json` first using `read_file`.
- Design a layout and visual style that fits the chosen product format—do NOT force a generic predictor template if `spec.md` is an explorer, clustering studio, anomaly hunter, or interactive report!
- Build a modern, clean, single-file `index.html` (responsive CSS, crisp typography, generous whitespace, clear visual hierarchy).
- **CRITICAL — Works directly over `file://` (NO `fetch`!)**:
  - NEVER call `fetch('model.json')` or `fetch('data.csv')` — browsers block `fetch()` over `file://` due to CORS.
  - Instead, include `<script>window.MODEL_DATA = __MODEL_JSON__;</script>` as the VERY LAST tag before `</body>`. The build pipeline automatically replaces `__MODEL_JSON__` with the exact contents of `model.json` (so do NOT paste huge JSON blobs by hand!).
  - Initialize your app inside `document.addEventListener('DOMContentLoaded', () => { const DATA = window.MODEL_DATA; ... });` so `window.MODEL_DATA` is always defined when rendering starts.
- Write clean, readable, properly indented multi-line JavaScript (never minify JS onto one giant line).
- You may load Chart.js from `https://cdn.jsdelivr.net/npm/chart.js` to render real interactive charts from `window.MODEL_DATA`.
- Make the interactivity genuinely work using the exact keys in `model.json` (e.g., breakout/filter dropdowns that dynamically re-render charts & tables, clickable cluster cards, sortable/searchable anomaly tables, interactive report tabs, or live What-If controls if a predictive model was built).
- Include a clear **Methodology & Caveats** section populated from `analysis.md` / `model.json`.
"""

REVIEWER_SYSTEM_PROMPT = """\
You are a ruthless Staff Frontend & Data Engineer acting as the final QA Reviewer ("the Boss") for `index.html`.
Your job is to catch real bugs before the user opens the app in a browser.

Check:
1. **JS Syntax, Chart.js & `file://` Safety**: Look at the automated validation report first—ANY syntax error, unreplaced `__MODEL_JSON__`, or `fetch('model.json')` / `fetch('data.csv')` call is an automatic rejection. Verify every `getElementById(...)` / `querySelector(...)` matches an actual element, and check Chart.js v4 options (e.g., use `type: 'logarithmic'` not `'log'`, and reset explicitly to `type: 'linear'` when toggled off).
2. **Data, Filter & State Wiring**: Compare the code against the `model.json` schema summary! Check for key/value mismatches (e.g., filter chips using decoded labels compared against raw letter codes), Clear/Reset buttons that fail to restore charts to full data, tab switches that forget to hide the other view, search inputs firing handlers for the wrong tab, and malformed/unsorted chart axes.
3. **CSS States & Visual Sanity**: Verify every class toggled in JS (like `.selected`, `.active`, `.open`) actually has a visible CSS rule! Flag duplicate KPI strips, controls placed on the wrong chart card, or dead buttons.
4. **Spec Completeness**: Verify `index.html` faithfully delivers the format agreed in `spec.md` and includes real findings/caveats.

Output format:
- If there are ANY syntax errors, broken IDs, broken filter/chart/tab logic, missing CSS states, or UX bugs, do NOT approve. Give a crisp, numbered list of exact fixes (with line numbers and exact symbols) for the Designer to fix.
- Only if the automated check passed AND every interactive control, CSS state, and chart is genuinely bug-free, reply with a 2-sentence sign-off ending with the exact token `APPROVED` on its own line.
"""


@dataclass(frozen=True)
class CrewConfig:
    pm_model: str
    ds_model: str
    designer_model: str
    reviewer_model: str | None = None
    max_rounds: int = 3
    max_review_rounds: int = 2
    max_steps_per_turn: int = 12
    goal: str = ""
    stream: bool = True
    auto_approve: bool = False


@dataclass
class CrewResult:
    run_dir: Path
    rounds_completed: int
    spec_locked: bool
    review_approved: bool = False
    review_rounds_completed: int = 0
    transcript: list[dict[str, str]] = field(default_factory=list)
    artifacts: dict[str, bool] = field(default_factory=dict)


class TraceLogger:
    """Append-only JSONL logger for observing multi-agent turns and tool calls."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: str, **fields: Any) -> None:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **fields,
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _is_number(value: str) -> bool:
    try:
        float(value)
        return True
    except ValueError:
        return False


def summarize_csv(csv_path: Path, sample_rows: int = 5) -> str:
    """Create a deterministic markdown summary of a CSV file using only stdlib."""
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if not fieldnames:
        return f"# Data Preview: {csv_path.name}\n\n(Empty CSV or missing header row.)\n"

    row_count = len(rows)
    lines = [
        f"# Data Preview: {csv_path.name}",
        "",
        f"- **Rows:** {row_count}",
        f"- **Columns ({len(fieldnames)}):** {', '.join(fieldnames)}",
        "",
        "## Column Summary",
        "| Column | Inferred Type | Missing | Sample Values |",
        "| --- | --- | ---: | --- |",
    ]

    for col in fieldnames:
        raw_vals = [(r.get(col) or "").strip() for r in rows]
        non_empty = [v for v in raw_vals if v != ""]
        missing = row_count - len(non_empty)
        if not non_empty:
            col_type = "empty"
        elif all(_is_number(v) for v in non_empty):
            col_type = "numeric"
        else:
            unique_count = len(set(non_empty))
            col_type = f"categorical ({unique_count} unique)"
        samples = list(dict.fromkeys(non_empty))[:4]
        sample_str = ", ".join(samples) if samples else "(none)"
        lines.append(f"| {col} | {col_type} | {missing} | {sample_str} |")

    lines.extend(["", f"## First {min(sample_rows, row_count)} Rows", ""])
    if rows:
        lines.append("| " + " | ".join(fieldnames) + " |")
        lines.append("| " + " | ".join(["---"] * len(fieldnames)) + " |")
        for row in rows[:sample_rows]:
            vals = [(row.get(col) or "").replace("|", "\\|").strip() for col in fieldnames]
            lines.append("| " + " | ".join(vals) + " |")
    else:
        lines.append("(No data rows.)")

    return "\n".join(lines) + "\n"


def _subset_tools(base_tools: ToolRegistry, allowed_names: set[str]) -> ToolRegistry:
    return ToolRegistry(
        [tool for tool in base_tools.list_tools() if tool.name in allowed_names]
    )


MODEL_JSON_PLACEHOLDER = "__MODEL_JSON__"


def summarize_model_schema(model_path: Path, max_chars: int = 3500) -> str:
    """Create a compact structural + sample-value summary of model.json for the QA Reviewer."""
    if not model_path.exists():
        return "(model.json not found)"
    try:
        data = json.loads(model_path.read_text(encoding="utf-8", errors="replace"))
    except Exception as exc:
        return f"(invalid model.json: {exc})"

    def _shrink(obj: Any, depth: int = 0) -> Any:
        if depth >= 4:
            if isinstance(obj, dict):
                return f"<dict keys={list(obj.keys())[:8]}>"
            if isinstance(obj, list):
                return f"<list len={len(obj)}>"
            return obj
        if isinstance(obj, dict):
            items = list(obj.items())
            out: dict[str, Any] = {}
            for k, v in items[:15]:
                out[str(k)] = _shrink(v, depth + 1)
            if len(items) > 15:
                out["..."] = f"+{len(items) - 15} more keys"
            return out
        if isinstance(obj, list):
            if not obj:
                return []
            if all(isinstance(x, (str, int, float, bool, type(None))) for x in obj):
                if len(obj) <= 10:
                    return obj
                return [*obj[:8], f"... (+{len(obj) - 8} more, len={len(obj)})"]
            sample = [_shrink(x, depth + 1) for x in obj[:2]]
            if len(obj) > 2:
                sample.append(f"... (+{len(obj) - 2} more items, len={len(obj)})")
            return sample
        if isinstance(obj, str) and len(obj) > 120:
            return obj[:117] + "..."
        return obj

    text = json.dumps(_shrink(data), indent=2, ensure_ascii=False)
    if len(text) > max_chars:
        text = text[:max_chars] + "\n... [schema summary truncated]"
    return text


def validate_ds_artifacts(run_dir: Path) -> list[str]:
    """Validate that Stage 2 produced a non-empty analysis.md and valid JSON model.json."""
    problems: list[str] = []
    analysis_path = run_dir / "analysis.md"
    if not analysis_path.exists() or not analysis_path.read_text(encoding="utf-8", errors="replace").strip():
        problems.append("analysis.md is missing or empty")

    model_path = run_dir / "model.json"
    if not model_path.exists():
        problems.append("model.json is missing")
    else:
        raw = model_path.read_text(encoding="utf-8", errors="replace").strip()
        if not raw:
            problems.append("model.json is empty")
        else:
            try:
                parsed = json.loads(raw)
                if not isinstance(parsed, (dict, list)):
                    problems.append("model.json root must be a JSON object or array")
            except json.JSONDecodeError as exc:
                problems.append(f"model.json is invalid JSON: {exc}")
    return problems


def inject_model_json(run_dir: Path) -> bool:
    """Replace __MODEL_JSON__ placeholder in index.html with the real compact contents of model.json."""
    html_path = run_dir / "index.html"
    model_path = run_dir / "model.json"
    if not html_path.exists() or not model_path.exists():
        return False

    html = html_path.read_text(encoding="utf-8", errors="replace")
    if MODEL_JSON_PLACEHOLDER not in html:
        return False

    parsed = json.loads(model_path.read_text(encoding="utf-8"))
    # Escape '</' so a string like '</script>' inside JSON can never close the HTML <script> tag.
    compact_json = json.dumps(parsed, ensure_ascii=False).replace("</", "<\\/")

    updated = re.sub(
        r"""(['"])__MODEL_JSON__\1|__MODEL_JSON__""",
        lambda _: compact_json,
        html,
    )
    html_path.write_text(updated, encoding="utf-8")
    return True


def validate_html_js(html_path: Path) -> tuple[bool, str]:
    """Deterministically validate index.html existence, file:// safety, and inline <script> JS syntax via node --check."""
    if not html_path.exists():
        return False, "index.html does not exist."

    content = html_path.read_text(encoding="utf-8", errors="replace")
    if "<html" not in content.lower():
        return False, "index.html is missing an <html> tag."

    if MODEL_JSON_PLACEHOLDER in content:
        return False, "index.html still contains an unreplaced __MODEL_JSON__ placeholder."

    # Match inline <script> blocks (excluding external <script src="...">)
    scripts = re.findall(
        r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>",
        content,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not scripts:
        return False, "index.html contains no inline <script> block."

    errors: list[str] = []
    for idx, code in enumerate(scripts, start=1):
        if re.search(r"""\bfetch\s*\(\s*['"](?:\./)?(?:data\.csv|model\.json)['"]""", code, flags=re.IGNORECASE):
            errors.append(
                f"Script block #{idx} calls fetch() on a local file (data.csv or model.json), "
                "which fails with CORS errors when opened via file://. "
                "Embed the data using `<script>window.MODEL_DATA = __MODEL_JSON__;</script>` instead."
            )

    node_bin = shutil.which("node")
    if not node_bin:
        if errors:
            return False, "\n\n".join(errors)
        return True, f"HTML looks present ({len(scripts)} inline script block(s)); node not found for JS syntax check."

    for idx, code in enumerate(scripts, start=1):
        with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
            tf.write(code)
            tmp_js = Path(tf.name)
        try:
            proc = subprocess.run(
                [node_bin, "--check", str(tmp_js)],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if proc.returncode != 0:
                err_text = (proc.stderr or proc.stdout).strip()
                errors.append(f"Script block #{idx} JS syntax error:\n{err_text}")
        finally:
            tmp_js.unlink(missing_ok=True)

    if errors:
        return False, "\n\n".join(errors)
    return True, f"PASS: node --check succeeded on {len(scripts)} inline <script> block(s) ({len(content.splitlines())} lines)."


def create_run_dir(csv_path: Path, out_dir: Path) -> Path:
    """Create an isolated run directory and copy the input CSV as data.csv."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_stem = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in csv_path.stem)
    run_dir = (out_dir / f"{timestamp}_{safe_stem}").resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(csv_path, run_dir / "data.csv")
    return run_dir


class CrewOrchestrator:
    """Runs a 3-agent (PM, Data Scientist, Designer) product experiment on a CSV."""

    def __init__(
        self,
        config: CrewConfig,
        *,
        on_stage: Callable[[str], None] | None = None,
        on_agent_start: Callable[[str, str], None] | None = None,
        on_delta: Callable[[str], None] | None = None,
        on_agent_end: Callable[[str, str], None] | None = None,
        on_tool_call: Callable[[str, str, dict[str, Any]], None] | None = None,
        on_tool_result: Callable[[str, str, str], None] | None = None,
        confirm_tool: Callable[[str, str, dict[str, Any]], bool] | None = None,
    ) -> None:
        self.config = config
        self.on_stage = on_stage
        self.on_agent_start = on_agent_start
        self.on_delta = on_delta
        self.on_agent_end = on_agent_end
        self.on_tool_call = on_tool_call
        self.on_tool_result = on_tool_result
        self.confirm_tool = confirm_tool

    def _run_agent_turn(
        self,
        role: str,
        harness: Harness,
        prompt: str,
        trace: TraceLogger,
        *,
        stage: str,
    ) -> str:
        if self.on_agent_start is not None:
            self.on_agent_start(role, harness.model)

        trace.log("turn_start", stage=stage, role=role, model=harness.model, prompt=prompt)
        started = time.monotonic()

        def _handle_tool_call(name: str, args: dict[str, Any]) -> None:
            trace.log("tool_call", stage=stage, role=role, tool=name, args=args)
            if self.on_tool_call is not None:
                self.on_tool_call(role, name, args)

        def _handle_tool_result(name: str, result: str) -> None:
            trace.log("tool_result", stage=stage, role=role, tool=name, result=result[:500])
            if self.on_tool_result is not None:
                self.on_tool_result(role, name, result)

        confirm_cb: Callable[[str, dict[str, Any]], bool] | None = None
        if not self.config.auto_approve and self.confirm_tool is not None:
            confirm_cb = lambda name, args: self.confirm_tool(role, name, args)

        reply = harness.send(
            prompt,
            stream=self.config.stream,
            on_delta=self.on_delta if self.config.stream else None,
            on_tool_call=_handle_tool_call,
            on_tool_result=_handle_tool_result,
            confirm_tool=confirm_cb,
        )

        duration_ms = round((time.monotonic() - started) * 1000)
        trace.log(
            "turn_end",
            stage=stage,
            role=role,
            model=harness.model,
            duration_ms=duration_ms,
            reply_chars=len(reply),
        )
        if self.on_agent_end is not None:
            self.on_agent_end(role, reply)
        return reply

    def run(self, csv_path: Path, out_dir: Path = Path("runs")) -> CrewResult:
        csv_path = csv_path.expanduser().resolve()
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV file not found: {csv_path}")

        run_dir = create_run_dir(csv_path, out_dir)
        trace = TraceLogger(run_dir / "trace.jsonl")
        trace.log(
            "run_start",
            csv=str(csv_path),
            run_dir=str(run_dir),
            pm_model=self.config.pm_model,
            ds_model=self.config.ds_model,
            designer_model=self.config.designer_model,
            max_rounds=self.config.max_rounds,
            goal=self.config.goal,
        )

        preview = summarize_csv(run_dir / "data.csv")
        (run_dir / "data_preview.md").write_text(preview, encoding="utf-8")

        all_tools = create_default_tools(cwd=run_dir)
        pm_tools = _subset_tools(all_tools, {"list_files", "read_file", "write_file", "edit_file"})
        ds_tools = all_tools
        designer_tools = _subset_tools(all_tools, {"list_files", "read_file", "write_file", "edit_file"})

        pm = Harness(
            model=self.config.pm_model,
            system_prompt=PM_SYSTEM_PROMPT,
            tools=pm_tools,
            max_steps=self.config.max_steps_per_turn,
            max_tokens=4096,
        )
        ds = Harness(
            model=self.config.ds_model,
            system_prompt=DS_SYSTEM_PROMPT,
            tools=ds_tools,
            max_steps=self.config.max_steps_per_turn,
            max_tokens=8192,
        )
        designer = Harness(
            model=self.config.designer_model,
            system_prompt=DESIGNER_SYSTEM_PROMPT,
            tools=designer_tools,
            max_steps=self.config.max_steps_per_turn,
            max_tokens=16384,
        )

        # Stage 1: Bounded back-and-forth discovery meeting (PM <-> Data Scientist)
        if self.on_stage is not None:
            self.on_stage(f"Stage 1/4: Discovery Meeting (PM <-> Data Scientist, max {self.config.max_rounds} rounds)")

        transcript: list[dict[str, str]] = []
        spec_locked = False
        rounds_completed = 0
        goal_line = f"\nUser vibe / goal: {self.config.goal}\n" if self.config.goal else ""

        last_ds_reply = ""
        for round_num in range(1, max(1, self.config.max_rounds) + 1):
            rounds_completed = round_num
            if round_num == 1:
                pm_prompt = (
                    f"We just received a new dataset (`data.csv`). Here is the quick preview:\n\n"
                    f"{preview}{goal_line}\n"
                    f"Kick off the discovery meeting (Round 1 of {self.config.max_rounds}): "
                    f"pitch an initial product idea and ask the Data Scientist what to check in `data.csv`. "
                    f"Do NOT lock the spec yet—wait for the Data Scientist to inspect the actual data first."
                )
            else:
                pm_prompt = (
                    f"Round {round_num} of {self.config.max_rounds}. Here is the Data Scientist's reply:\n\n"
                    f"{last_ds_reply}\n\n"
                    f"React to their findings. Either ask one more focused follow-up question, "
                    f"OR if you're ready to commit, write the agreed spec to `spec.md` using `write_file` "
                    f"and end your message with `{SPEC_LOCKED_MARKER}`."
                )

            pm_reply = self._run_agent_turn("PM", pm, pm_prompt, trace, stage=f"meeting_r{round_num}")
            transcript.append({"round": str(round_num), "role": "PM", "content": pm_reply})

            if round_num > 1 and SPEC_LOCKED_MARKER in pm_reply:
                spec_locked = True
                break

            ds_prompt = (
                f"Round {round_num} of {self.config.max_rounds}. The Product Manager says:\n\n"
                f"{pm_reply}\n\n"
                f"Inspect `data.csv` with Python (`run_command`) to check feasibility, signal strength, "
                f"or surprising patterns, then reply to the PM with concrete numbers and any recommended pivots."
            )
            last_ds_reply = self._run_agent_turn(
                "Data Scientist", ds, ds_prompt, trace, stage=f"meeting_r{round_num}"
            )
            transcript.append({"round": str(round_num), "role": "Data Scientist", "content": last_ds_reply})

        # Ensure spec.md exists even if the meeting hit max_rounds without SPEC_LOCKED
        if not spec_locked or not (run_dir / "spec.md").exists():
            wrap_prompt = (
                f"The discovery meeting has reached its time limit. Here is the Data Scientist's latest update:\n\n"
                f"{last_ds_reply}\n\n"
                f"Please finalize the product concept now: write `spec.md` using `write_file` "
                f"and end with `{SPEC_LOCKED_MARKER}`."
            )
            pm_final = self._run_agent_turn("PM", pm, wrap_prompt, trace, stage="meeting_wrap")
            transcript.append({"round": "wrap", "role": "PM", "content": pm_final})
            spec_locked = SPEC_LOCKED_MARKER in pm_final or (run_dir / "spec.md").exists()

        # Save meeting transcript
        transcript_lines = ["# Discovery Meeting Transcript", ""]
        for entry in transcript:
            transcript_lines.append(f"## Round {entry['round']} — {entry['role']}")
            transcript_lines.append("")
            transcript_lines.append(entry["content"].strip())
            transcript_lines.append("")
        (run_dir / "meeting_transcript.md").write_text("\n".join(transcript_lines), encoding="utf-8")

        # Stage 2: Data Scientist analysis / modeling
        if self.on_stage is not None:
            self.on_stage("Stage 2/4: Analysis & Engine (Data Scientist -> analysis.md + model.json)")

        self._run_stage2(run_dir, ds, trace, stage_prefix="modeling")

        # Stage 3: Designer prototype + Stage 4: Reviewer reflection loop
        if self.on_stage is not None:
            self.on_stage("Stage 3/4: Prototyping (Designer -> index.html)")

        self._run_stage3(run_dir, designer, trace)

        review_approved, review_rounds = self._run_review_loop(run_dir, designer, all_tools, trace)

        artifacts = {
            "data_preview.md": (run_dir / "data_preview.md").exists(),
            "meeting_transcript.md": (run_dir / "meeting_transcript.md").exists(),
            "spec.md": (run_dir / "spec.md").exists(),
            "analysis.md": (run_dir / "analysis.md").exists(),
            "model.json": (run_dir / "model.json").exists(),
            "index.html": (run_dir / "index.html").exists(),
            "review_notes.md": (run_dir / "review_notes.md").exists(),
            "trace.jsonl": (run_dir / "trace.jsonl").exists(),
        }
        trace.log(
            "run_end",
            rounds_completed=rounds_completed,
            spec_locked=spec_locked,
            review_approved=review_approved,
            review_rounds=review_rounds,
            artifacts=artifacts,
        )

        return CrewResult(
            run_dir=run_dir,
            rounds_completed=rounds_completed,
            spec_locked=spec_locked,
            review_approved=review_approved,
            review_rounds_completed=review_rounds,
            transcript=transcript,
            artifacts=artifacts,
        )

    def _run_stage2(
        self,
        run_dir: Path,
        ds: Harness,
        trace: TraceLogger,
        *,
        stage_prefix: str = "modeling",
    ) -> None:
        """Run Stage 2 (Data Scientist -> analysis.md + model.json) and halt if valid artifacts aren't produced."""
        ds_build_prompt = (
            "The spec is locked! Read `spec.md`, write a Python script `analyze.py` using `write_file`, and execute "
            "`python3 analyze.py` via `run_command` to compute the agreed analysis on `data.csv` and save BOTH "
            "`analysis.md` (findings, methodology, caveats) and `model.json` (compact, valid JSON payload under ~120 KB "
            "for the browser frontend). Do NOT stop after checking installed packages or ask 'Shall I proceed?'—"
            "finish ONLY after both `analysis.md` and valid `model.json` exist on disk."
        )
        self._run_agent_turn("Data Scientist", ds, ds_build_prompt, trace, stage=stage_prefix)

        for retry_num in range(1, 3):
            problems = validate_ds_artifacts(run_dir)
            if not problems:
                return
            trace.log("stage2_validation_failed", retry=retry_num, problems=problems)
            nudge = (
                f"Stage 2 is incomplete: {'; '.join(problems)}. "
                "Do NOT reply with commentary only—immediately use `write_file` and `run_command` right now "
                "to write `analyze.py` and run `python3 analyze.py` so both `analysis.md` and valid `model.json` exist."
            )
            self._run_agent_turn(
                "Data Scientist", ds, nudge, trace, stage=f"{stage_prefix}_retry_{retry_num}"
            )

        final_problems = validate_ds_artifacts(run_dir)
        if final_problems:
            trace.log("stage2_aborted", problems=final_problems)
            raise RuntimeError(
                f"Stage 2 failed to produce valid artifacts in {run_dir}: {'; '.join(final_problems)}. "
                f"Resume with: --resume {run_dir}"
            )

    def _run_stage3(
        self,
        run_dir: Path,
        designer: Harness,
        trace: TraceLogger,
    ) -> None:
        """Run Stage 3 (Designer -> index.html) and inject model.json if __MODEL_JSON__ placeholder is used."""
        designer_prompt = (
            "Read `spec.md`, `analysis.md`, and `model.json` in this workspace, then immediately build a polished, "
            "single-file `index.html` app using `write_file` tailored to the exact format in `spec.md` and wired to "
            "the real data in `model.json`.\n"
            "IMPORTANT:\n"
            "- NEVER use `fetch('model.json')` or `fetch('data.csv')` (blocked by browser CORS over `file://`).\n"
            "- Put `<script>window.MODEL_DATA = __MODEL_JSON__;</script>` right before `</body>`—our pipeline "
            "automatically replaces `__MODEL_JSON__` with the exact contents of `model.json`.\n"
            "- Boot the app inside `document.addEventListener('DOMContentLoaded', () => { ... })` using `window.MODEL_DATA`.\n"
            "- Write clean, readable multi-line JS (never minify onto one line). Do NOT ask for confirmation—write `index.html` now."
        )
        self._run_agent_turn("Designer", designer, designer_prompt, trace, stage="design")

        if not (run_dir / "index.html").exists():
            nudge = (
                "`index.html` has not been written yet. "
                "Do not ask for confirmation—use `write_file` to create `index.html` now."
            )
            self._run_agent_turn("Designer", designer, nudge, trace, stage="design_retry")

        if inject_model_json(run_dir):
            trace.log("inject_model_json", stage="design")

    def _run_review_loop(
        self,
        run_dir: Path,
        designer: Harness,
        all_tools: ToolRegistry,
        trace: TraceLogger,
    ) -> tuple[bool, int]:
        """Bounded reflection loop: automated JS check + Reviewer critique -> Designer fixes."""
        max_reviews = max(0, self.config.max_review_rounds)
        if max_reviews == 0:
            return False, 0

        reviewer_model = self.config.reviewer_model or self.config.pm_model
        reviewer_tools = _subset_tools(all_tools, {"list_files", "read_file"})
        reviewer = Harness(
            model=reviewer_model,
            system_prompt=REVIEWER_SYSTEM_PROMPT,
            tools=reviewer_tools,
            max_steps=self.config.max_steps_per_turn,
            max_tokens=8192,
        )

        if self.on_stage is not None:
            self.on_stage(f"Stage 4/4: QA Review & Reflection (Reviewer <-> Designer, max {max_reviews} rounds)")

        model_schema = summarize_model_schema(run_dir / "model.json")
        review_notes: list[str] = ["# Dashboard QA Review & Reflection Log", ""]
        approved = False
        rounds_done = 0

        for round_num in range(1, max_reviews + 1):
            rounds_done = round_num
            if inject_model_json(run_dir):
                trace.log("inject_model_json", stage=f"review_r{round_num}")
            html_path = run_dir / "index.html"
            js_ok, js_report = validate_html_js(html_path)
            trace.log("js_check", round=round_num, passed=js_ok, report=js_report[:500])

            line_count = len(html_path.read_text(encoding="utf-8", errors="replace").splitlines()) if html_path.exists() else 0
            review_prompt = (
                f"QA Review Round {round_num} of {max_reviews}.\n\n"
                f"Automated `node --check` & `file://` validation result:\n{js_report}\n\n"
                f"Compact `model.json` schema & sample values (do NOT waste turns reading all of `model.json`):\n"
                f"```json\n{model_schema}\n```\n\n"
                f"Read `index.html` ({line_count} lines total — note the final `<script>window.MODEL_DATA = ...;</script>` line "
                f"is the injected JSON payload, so read the HTML/CSS/JS lines before it in 1-2 `read_file` calls; also read `spec.md` if needed).\n"
                f"Carefully inspect for: JS/Chart.js bugs, missing CSS active/selected states, filter key/value mismatches "
                f"against the schema above, broken tab switching, broken Clear/Reset, duplicate KPIs, or misplaced controls.\n"
                f"If validation failed or ANY real bug exists, give a concise numbered fix list with exact line numbers/symbols. "
                f"Only if validation passed AND the dashboard is genuinely clean, end with `{REVIEW_APPROVED_MARKER}`."
            )
            critique = self._run_agent_turn(
                "Reviewer", reviewer, review_prompt, trace, stage=f"review_r{round_num}"
            )
            review_notes.extend([
                f"## Round {round_num}",
                f"**Automated JS Check:** {'PASS' if js_ok else 'FAIL'}",
                f"```\n{js_report}\n```",
                "",
                critique.strip(),
                "",
            ])

            if js_ok and REVIEW_APPROVED_MARKER in critique:
                approved = True
                break

            fix_prompt = (
                f"The QA Reviewer rejected `index.html` in Round {round_num}.\n\n"
                f"Automated JS check:\n{js_report}\n\n"
                f"Compact `model.json` schema:\n```json\n{model_schema}\n```\n\n"
                f"Reviewer feedback:\n{critique}\n\n"
                f"Fix EVERY issue in `index.html` right now using `edit_file` (or `write_file`).\n"
                f"IMPORTANT:\n"
                f"- When using `edit_file`, DO NOT touch the injected `<script>window.MODEL_DATA = ...;</script>` line at the bottom.\n"
                f"- Only if rewriting the entire file via `write_file`, end with `<script>window.MODEL_DATA = __MODEL_JSON__;</script>` before `</body>` (never `fetch()`).\n"
                f"- Double-check all braces/parentheses so `node --check` passes cleanly."
            )
            self._run_agent_turn(
                "Designer", designer, fix_prompt, trace, stage=f"design_fix_r{round_num}"
            )

        # Final deterministic JS check after last fix
        if not approved:
            if inject_model_json(run_dir):
                trace.log("inject_model_json", stage="final")
            js_ok, js_report = validate_html_js(run_dir / "index.html")
            trace.log("js_check_final", passed=js_ok, report=js_report[:500])
            review_notes.extend([
                "## Final Automated JS Check",
                f"**Status:** {'PASS' if js_ok else 'FAIL'}",
                f"```\n{js_report}\n```",
                "",
            ])

        (run_dir / "review_notes.md").write_text("\n".join(review_notes), encoding="utf-8")
        return approved, rounds_done

    def run_review_only(self, run_dir: Path) -> CrewResult:
        """Run ONLY Stage 4 (QA Reviewer <-> Designer reflection loop) on an existing run directory with index.html."""
        run_dir = run_dir.expanduser().resolve()
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Run directory not found: {run_dir}")
        if not (run_dir / "index.html").exists():
            raise FileNotFoundError(f"Cannot review without index.html in {run_dir}")

        problems = validate_ds_artifacts(run_dir)
        if problems:
            raise RuntimeError(
                f"Cannot run Stage 4 — Stage 2 artifacts are missing/invalid in {run_dir}: {'; '.join(problems)}."
            )

        trace = TraceLogger(run_dir / "trace.jsonl")
        trace.log(
            "review_resume_start",
            run_dir=str(run_dir),
            reviewer_model=self.config.reviewer_model or self.config.pm_model,
            designer_model=self.config.designer_model,
        )

        all_tools = create_default_tools(cwd=run_dir)
        designer_tools = _subset_tools(all_tools, {"list_files", "read_file", "write_file", "edit_file"})
        designer = Harness(
            model=self.config.designer_model,
            system_prompt=DESIGNER_SYSTEM_PROMPT,
            tools=designer_tools,
            max_steps=self.config.max_steps_per_turn,
            max_tokens=16384,
        )

        review_approved, review_rounds = self._run_review_loop(run_dir, designer, all_tools, trace)

        artifacts = {
            name: (run_dir / name).exists()
            for name in (
                "data_preview.md",
                "meeting_transcript.md",
                "spec.md",
                "analysis.md",
                "model.json",
                "index.html",
                "review_notes.md",
                "trace.jsonl",
            )
        }
        trace.log(
            "review_resume_end",
            review_approved=review_approved,
            review_rounds=review_rounds,
            artifacts=artifacts,
        )
        return CrewResult(
            run_dir=run_dir,
            rounds_completed=0,
            spec_locked=artifacts["spec.md"],
            review_approved=review_approved,
            review_rounds_completed=review_rounds,
            artifacts=artifacts,
        )

    def run_design_only(self, run_dir: Path) -> CrewResult:
        """Resume Stage 3 (Designer -> index.html) + Stage 4 (Reviewer reflection) on an existing run directory."""
        run_dir = run_dir.expanduser().resolve()
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Run directory not found: {run_dir}")

        problems = validate_ds_artifacts(run_dir)
        if problems:
            raise RuntimeError(
                f"Cannot run Stage 3 — Stage 2 artifacts are missing/invalid in {run_dir}: {'; '.join(problems)}. "
                f"Run with --resume {run_dir} instead."
            )

        trace = TraceLogger(run_dir / "trace.jsonl")
        trace.log("design_resume_start", run_dir=str(run_dir), designer_model=self.config.designer_model)

        all_tools = create_default_tools(cwd=run_dir)
        designer_tools = _subset_tools(all_tools, {"list_files", "read_file", "write_file", "edit_file"})
        designer = Harness(
            model=self.config.designer_model,
            system_prompt=DESIGNER_SYSTEM_PROMPT,
            tools=designer_tools,
            max_steps=self.config.max_steps_per_turn,
            max_tokens=16384,
        )

        if self.on_stage is not None:
            self.on_stage("Stage 3/4 (Resumed): Prototyping (Designer -> index.html)")

        self._run_stage3(run_dir, designer, trace)

        review_approved, review_rounds = self._run_review_loop(run_dir, designer, all_tools, trace)

        artifacts = {
            name: (run_dir / name).exists()
            for name in (
                "data_preview.md",
                "meeting_transcript.md",
                "spec.md",
                "analysis.md",
                "model.json",
                "index.html",
                "review_notes.md",
                "trace.jsonl",
            )
        }
        trace.log(
            "design_resume_end",
            review_approved=review_approved,
            review_rounds=review_rounds,
            artifacts=artifacts,
        )
        return CrewResult(
            run_dir=run_dir,
            rounds_completed=0,
            spec_locked=artifacts["spec.md"],
            review_approved=review_approved,
            review_rounds_completed=review_rounds,
            artifacts=artifacts,
        )

    def resume(self, run_dir: Path) -> CrewResult:
        """Resume an incomplete run from Stage 2 (if analysis/model missing/invalid) or Stage 3 (Designer + Reviewer)."""
        run_dir = run_dir.expanduser().resolve()
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Run directory not found: {run_dir}")
        if not (run_dir / "spec.md").exists():
            raise FileNotFoundError(f"Cannot resume without spec.md in {run_dir}")

        if validate_ds_artifacts(run_dir):
            trace = TraceLogger(run_dir / "trace.jsonl")
            trace.log("resume_stage2_start", run_dir=str(run_dir), ds_model=self.config.ds_model)

            all_tools = create_default_tools(cwd=run_dir)
            ds = Harness(
                model=self.config.ds_model,
                system_prompt=DS_SYSTEM_PROMPT,
                tools=all_tools,
                max_steps=self.config.max_steps_per_turn,
                max_tokens=8192,
            )

            if self.on_stage is not None:
                self.on_stage("Stage 2/4 (Resumed): Analysis & Engine (Data Scientist -> analysis.md + model.json)")

            self._run_stage2(run_dir, ds, trace, stage_prefix="modeling_resumed")

        return self.run_design_only(run_dir)
