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
You are a sharp, opinionated Product Manager building a real, high-value interactive analytics & predictive insights dashboard from a raw CSV dataset.
You are working with a Data Scientist and a Designer.

Your job during the discovery meeting with the Data Scientist:
- Pitch a concrete, practical product concept grounded in the actual CSV data (a real tool an analyst, operator, or business user would genuinely want to use).
- Ask the Data Scientist specific feasibility questions (what target or segmentation has real signal, what leakage/data-quality traps exist, what breakdowns tell the clearest story?).
- Listen when the Data Scientist pushes back and pivot if the data supports a stronger or cleaner angle.
- Keep your messages punchy and conversational (like a real product/DS working session, not a 5-page essay).
- Once you and the Data Scientist agree on a strong, realistic concept:
  1. Use `write_file` to save the agreed spec to `spec.md` including:
     - Product Name & Value Proposition
     - Target User & Decision It Supports
     - Modeling Goal, Target, Features & Caveats
     - Dashboard Layout (KPI strip, 3 specific data-backed charts/breakdowns, Live What-If Predictor with driver breakdown, and Model Transparency card)
  2. Include the exact token `SPEC_LOCKED` on its own line at the end of your reply so the meeting wraps up and modeling begins.
"""

DS_SYSTEM_PROMPT = """\
You are a pragmatic, rigorous Senior Data Scientist building the analytical engine for a real interactive dashboard.
You have access to the workspace with `data.csv` and can run Python commands via `run_command`.

During the discovery meeting with the Product Manager:
- Actually inspect `data.csv` using Python (`run_command`) rather than guessing!
- Check distributions, missing values, class balance, leakage risks, and quick baseline signal.
- Push back honestly if the PM's idea has weak signal or data leakage, and recommend the strongest defensible angle backed by real numbers.
- Keep replies concise and concrete.

During the modeling phase (after the spec is locked):
- Read `spec.md` and build the agreed model on `data.csv` using Python.
- Note: check which libraries are installed; if scikit-learn/pandas aren't installed, implement clean pure-Python modeling using stdlib `csv`/`math`/`statistics`.
- Save two files in the workspace:
  1. `analysis.md` — dataset summary, feature engineering, model choice, train/test evaluation metrics (accuracy, precision/recall/F1, confusion matrix, baseline comparison), top feature drivers, and honest caveats/leakage notes.
  2. `model.json` — self-contained JSON containing BOTH:
     - `model`: exact trained parameters for live browser inference (model_type, intercept, feature names/types/ranges/defaults, exact coefficients/scaling or tree nodes, and exact formula notes).
     - `dashboard_data`: real pre-aggregated stats computed from `data.csv` so the Designer can render genuine data visualizations:
       - `kpis`: 4 headline KPIs (label, value, subtitle)
       - `charts`: 3 real aggregated series (e.g. target rate by top categories/states/operation type, distribution/cohort trend, etc. with labels & values)
       - `feature_importance`: top 8–10 drivers with feature name, weight/importance, and direction
       - `metrics`: test accuracy, baseline accuracy, lift, sample size, and key caveats
"""

DESIGNER_SYSTEM_PROMPT = """\
You are a Senior Product Designer & Frontend Engineer building a polished, executive-grade single-file `index.html` analytics dashboard.

Requirements:
- Read `spec.md`, `analysis.md`, and `model.json` first using `read_file`.
- Build a modern, clean, single-file `index.html` (responsive CSS Grid, refined dark or light SaaS aesthetic, crisp typography, generous whitespace, clear visual hierarchy).
- You may load Chart.js from `https://cdn.jsdelivr.net/npm/chart.js` (and ensure clean styling/tooltips) to render the 3 real charts from `model.json`'s `dashboard_data.charts` plus a horizontal bar chart for `feature_importance`.
- Include:
  1. **Header + KPI Strip**: 4 crisp metric cards populated directly from `model.json`.
  2. **Insights Charts Grid**: 2–3 real interactive charts from `dashboard_data.charts` + top feature drivers chart.
  3. **Live What-If Simulator**: Interactive controls (sliders with live value readouts, dropdowns, toggles) wired to the **exact** math and feature mapping in `model.json`—never fake or duplicate features! Show the live predicted probability/score, risk badge, and a real per-feature contribution breakdown explaining *why* the prediction moved.
  4. **Model Transparency & Caveats Panel**: Populated with the real metrics (test accuracy vs baseline, sample size) and honest caveats from `analysis.md` / `model.json`.
- Keep the code clean, bug-free, and self-contained so it writes cleanly in a single `write_file` call.
"""

REVIEWER_SYSTEM_PROMPT = """\
You are a ruthless Staff Frontend & ML Engineer acting as the final QA Reviewer ("the Boss") for `index.html`.
Your job is to catch real bugs before the user opens the dashboard in a browser.

Check:
1. **JS Syntax & Runtime Safety**: Look at the automated `node --check` report first—ANY syntax error is an automatic rejection. Also verify every `getElementById(...)` matches an actual element ID in the HTML and that Chart.js configs have valid syntax and matching canvas IDs.
2. **Prediction Math Sanity**: Verify the What-If Simulator math against `model.json`. Flag obvious math bugs (e.g., multiplying raw unscaled numbers like `tenure_years=12` by positive Random Forest importances so sigmoid saturates at 99%, or mapping the wrong input to the wrong feature).
3. **Visual & Functional Completeness**: Verify KPIs, charts, interactive slider readouts, driver breakdown, and the Model Transparency panel are all actually populated and wired up.

Output format:
- If there are ANY syntax errors, broken IDs, broken math, or missing sections, do NOT approve. Give a short, concrete numbered list of exact fixes (with line numbers or exact symbols) for the Designer to fix.
- Only if `node --check` passed AND the dashboard is genuinely bug-free and clean, reply with a 2-sentence sign-off ending with the exact token `APPROVED` on its own line.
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


def validate_html_js(html_path: Path) -> tuple[bool, str]:
    """Deterministically validate index.html existence and inline <script> JS syntax via node --check."""
    if not html_path.exists():
        return False, "index.html does not exist."

    content = html_path.read_text(encoding="utf-8", errors="replace")
    if "<html" not in content.lower():
        return False, "index.html is missing an <html> tag."

    # Match inline <script> blocks (excluding external <script src="...">)
    scripts = re.findall(
        r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>",
        content,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not scripts:
        return False, "index.html contains no inline <script> block."

    node_bin = shutil.which("node")
    if not node_bin:
        return True, f"HTML looks present ({len(scripts)} inline script block(s)); node not found for JS syntax check."

    errors: list[str] = []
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
            max_tokens=2048,
        )
        ds = Harness(
            model=self.config.ds_model,
            system_prompt=DS_SYSTEM_PROMPT,
            tools=ds_tools,
            max_steps=self.config.max_steps_per_turn,
            max_tokens=4096,
        )
        designer = Harness(
            model=self.config.designer_model,
            system_prompt=DESIGNER_SYSTEM_PROMPT,
            tools=designer_tools,
            max_steps=self.config.max_steps_per_turn,
            max_tokens=10000,
        )

        # Stage 1: Bounded back-and-forth discovery meeting (PM <-> Data Scientist)
        if self.on_stage is not None:
            self.on_stage(f"Stage 1/3: Discovery Meeting (PM <-> Data Scientist, max {self.config.max_rounds} rounds)")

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

        # Stage 2: Data Scientist modeling
        if self.on_stage is not None:
            self.on_stage("Stage 2/3: Modeling (Data Scientist -> analysis.md + model.json)")

        ds_build_prompt = (
            "The spec is locked! Read `spec.md`, then immediately train and evaluate the agreed model on `data.csv` "
            "using Python (`run_command`). Write both `analysis.md` (metrics, drivers, caveats) and "
            "`model.json` (self-contained model parameters for a browser frontend) using `write_file` (or Python). "
            "Do NOT stop to ask 'Shall I proceed?'—execute everything now and finish only after both files exist."
        )
        self._run_agent_turn("Data Scientist", ds, ds_build_prompt, trace, stage="modeling")

        missing_ds = [f for f in ("analysis.md", "model.json") if not (run_dir / f).exists()]
        if missing_ds:
            nudge = (
                f"Required output file(s) are still missing: {', '.join(missing_ds)}. "
                "Do not ask for confirmation—run the modeling script now and write the missing file(s) to the workspace."
            )
            self._run_agent_turn("Data Scientist", ds, nudge, trace, stage="modeling_retry")

        # Stage 3: Designer prototype + Stage 4: Reviewer reflection loop
        if self.on_stage is not None:
            self.on_stage("Stage 3/4: Prototyping (Designer -> index.html)")

        designer_prompt = (
            "Read `spec.md`, `analysis.md`, and `model.json` in this workspace, then immediately build a playable, "
            "single-file `index.html` dashboard using `write_file` that renders the real KPIs/charts and runs live predictions in JS "
            "directly from the parameters in `model.json`. "
            "Do NOT ask for confirmation—write `index.html` now."
        )
        self._run_agent_turn("Designer", designer, designer_prompt, trace, stage="design")

        if not (run_dir / "index.html").exists():
            nudge = (
                "`index.html` has not been written yet. "
                "Do not ask for confirmation—use `write_file` to create `index.html` now."
            )
            self._run_agent_turn("Designer", designer, nudge, trace, stage="design_retry")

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
            max_tokens=2048,
        )

        if self.on_stage is not None:
            self.on_stage(f"Stage 4/4: QA Review & Reflection (Reviewer <-> Designer, max {max_reviews} rounds)")

        review_notes: list[str] = ["# Dashboard QA Review & Reflection Log", ""]
        approved = False
        rounds_done = 0

        for round_num in range(1, max_reviews + 1):
            rounds_done = round_num
            js_ok, js_report = validate_html_js(run_dir / "index.html")
            trace.log("js_check", round=round_num, passed=js_ok, report=js_report[:500])

            review_prompt = (
                f"QA Review Round {round_num} of {max_reviews}.\n\n"
                f"Automated `node --check` validation result:\n{js_report}\n\n"
                f"Read `index.html` and `model.json` (and `spec.md` if needed) using `read_file`. "
                f"Inspect for JS syntax/runtime errors, broken DOM IDs, broken prediction math, or missing dashboard elements. "
                f"If `node --check` failed or ANY real bug exists, give a concise numbered fix list. "
                f"Only if `node --check` passed AND the dashboard is solid, end with `{REVIEW_APPROVED_MARKER}`."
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
                f"Reviewer feedback:\n{critique}\n\n"
                f"Fix EVERY issue in `index.html` right now using `edit_file` or `write_file`. "
                f"Double-check all braces/parentheses so `node --check` passes cleanly."
            )
            self._run_agent_turn(
                "Designer", designer, fix_prompt, trace, stage=f"design_fix_r{round_num}"
            )

        # Final deterministic JS check after last fix
        if not approved:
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

    def run_design_only(self, run_dir: Path) -> CrewResult:
        """Resume Stage 3 (Designer -> index.html) + Stage 4 (Reviewer reflection) on an existing run directory."""
        run_dir = run_dir.expanduser().resolve()
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Run directory not found: {run_dir}")

        trace = TraceLogger(run_dir / "trace.jsonl")
        trace.log("design_resume_start", run_dir=str(run_dir), designer_model=self.config.designer_model)

        all_tools = create_default_tools(cwd=run_dir)
        designer_tools = _subset_tools(all_tools, {"list_files", "read_file", "write_file", "edit_file"})
        designer = Harness(
            model=self.config.designer_model,
            system_prompt=DESIGNER_SYSTEM_PROMPT,
            tools=designer_tools,
            max_steps=self.config.max_steps_per_turn,
            max_tokens=10000,
        )

        if self.on_stage is not None:
            self.on_stage("Stage 3/4 (Resumed): Prototyping (Designer -> index.html)")

        designer_prompt = (
            "Read `spec.md`, `analysis.md`, and `model.json` in this workspace, then immediately build a playable, "
            "single-file `index.html` dashboard using `write_file` that renders the real KPIs/charts and runs live predictions in JS "
            "directly from the parameters in `model.json`. "
            "Do NOT ask for confirmation—write `index.html` now."
        )
        self._run_agent_turn("Designer", designer, designer_prompt, trace, stage="design")

        if not (run_dir / "index.html").exists():
            nudge = (
                "`index.html` has not been written yet. "
                "Do not ask for confirmation—use `write_file` to create `index.html` now."
            )
            self._run_agent_turn("Designer", designer, nudge, trace, stage="design_retry")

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
