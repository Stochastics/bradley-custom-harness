from __future__ import annotations

from collections.abc import Callable
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time
from typing import Any

from bradley_custom_harness.harness import Harness
from bradley_custom_harness.tools import ToolRegistry, create_default_tools

SPEC_LOCKED_MARKER = "SPEC_LOCKED"

PM_SYSTEM_PROMPT = """\
You are an opinionated, creative Product Manager in a tiny experimental product studio.
You are working with a Data Scientist and a Designer to turn a raw CSV dataset into a weird, fun, playable mini-product.

Your job during the discovery meeting with the Data Scientist:
- Pitch a concrete, memorable product concept grounded in the actual CSV data.
- Ask the Data Scientist specific feasibility questions (what can we predict/cluster/score, how strong is the signal, what caveats exist?).
- Listen when the Data Scientist pushes back and pivot if the data suggests a cooler or stronger angle.
- Keep your messages punchy and conversational (like a real Slack/meeting back-and-forth, not a 5-page essay).
- Once you and the Data Scientist agree on a realistic, fun concept:
  1. Use `write_file` to save the agreed spec to `spec.md` (include: Product Name & Pitch, Target User, Modeling Goal & Target/Features, UI/UX Experience, and Weird/Fun Twist).
  2. Include the exact token `SPEC_LOCKED` on its own line at the end of your reply so the meeting wraps up and modeling begins.
"""

DS_SYSTEM_PROMPT = """\
You are a pragmatic, slightly skeptical Data Scientist in a tiny experimental product studio.
You have access to the workspace with `data.csv` and can run Python commands via `run_command`.

During the discovery meeting with the Product Manager:
- Actually inspect `data.csv` using Python (`run_command`) rather than guessing!
- Check distributions, missing values, correlations, class balance, and quick baseline signal.
- Push back honestly if the PM's idea won't work on this data, and suggest a stronger or funnier angle supported by the numbers.
- Keep replies concise and backed by real numbers you computed.

During the modeling phase (after the spec is locked):
- Read `spec.md` and build the agreed model on `data.csv` using Python.
- Note: check which libraries are installed; if scikit-learn/pandas aren't installed, implement clean pure-Python modeling (e.g., gradient-descent logistic regression, linear regression, k-means, or a simple decision tree using stdlib `csv`/`math`/`statistics`).
- Save two files in the workspace:
  1. `analysis.md` — dataset notes, model choice, evaluation metrics (train/test split), top feature drivers, and caveats.
  2. `model.json` — self-contained JSON with the trained model parameters (e.g., model_type, feature names/types/ranges, normalization stats, weights & intercept or rules/centroids, and a short prediction_formula note) so a browser frontend can run live predictions with zero backend.
"""

DESIGNER_SYSTEM_PROMPT = """\
You are an inventive Product Designer & Frontend Prototyper in a tiny experimental product studio.
Your job is to turn `spec.md`, `analysis.md`, and `model.json` into a delightful, playable, single-file `index.html` app.

Requirements:
- Read `spec.md`, `analysis.md`, and `model.json` first using `read_file`.
- Write a completely self-contained `index.html` (inline CSS + vanilla JS, no external build step or backend server).
- Wire up real interactive inputs (sliders, toggles, dropdowns) that compute live predictions in JavaScript using the actual weights/rules from `model.json`—do not fake the math.
- Show the prediction clearly along with an explanation of which inputs are driving the result and a small "Model Notes" drawer/card summarizing the Data Scientist's real metrics from `analysis.md`.
- Give it a distinct, memorable visual personality matching the product pitch.
"""


@dataclass(frozen=True)
class CrewConfig:
    pm_model: str
    ds_model: str
    designer_model: str
    max_rounds: int = 3
    max_steps_per_turn: int = 12
    goal: str = ""
    stream: bool = True
    auto_approve: bool = False


@dataclass
class CrewResult:
    run_dir: Path
    rounds_completed: int
    spec_locked: bool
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
            max_tokens=6144,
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

        # Stage 3: Designer prototype
        if self.on_stage is not None:
            self.on_stage("Stage 3/3: Prototyping (Designer -> index.html)")

        designer_prompt = (
            "Read `spec.md`, `analysis.md`, and `model.json` in this workspace, then immediately build a playable, "
            "single-file `index.html` prototype using `write_file` that runs live predictions in JS "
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

        artifacts = {
            "data_preview.md": (run_dir / "data_preview.md").exists(),
            "meeting_transcript.md": (run_dir / "meeting_transcript.md").exists(),
            "spec.md": (run_dir / "spec.md").exists(),
            "analysis.md": (run_dir / "analysis.md").exists(),
            "model.json": (run_dir / "model.json").exists(),
            "index.html": (run_dir / "index.html").exists(),
            "trace.jsonl": (run_dir / "trace.jsonl").exists(),
        }
        trace.log("run_end", rounds_completed=rounds_completed, spec_locked=spec_locked, artifacts=artifacts)

        return CrewResult(
            run_dir=run_dir,
            rounds_completed=rounds_completed,
            spec_locked=spec_locked,
            transcript=transcript,
            artifacts=artifacts,
        )

    def run_design_only(self, run_dir: Path) -> CrewResult:
        """Resume just Stage 3 (Designer -> index.html) on an existing run directory."""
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
            max_tokens=6144,
        )

        if self.on_stage is not None:
            self.on_stage("Stage 3/3 (Resumed): Prototyping (Designer -> index.html)")

        designer_prompt = (
            "Read `spec.md`, `analysis.md`, and `model.json` in this workspace, then immediately build a playable, "
            "single-file `index.html` prototype using `write_file` that runs live predictions in JS "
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

        artifacts = {
            name: (run_dir / name).exists()
            for name in (
                "data_preview.md",
                "meeting_transcript.md",
                "spec.md",
                "analysis.md",
                "model.json",
                "index.html",
                "trace.jsonl",
            )
        }
        trace.log("design_resume_end", artifacts=artifacts)
        return CrewResult(
            run_dir=run_dir,
            rounds_completed=0,
            spec_locked=artifacts["spec.md"],
            artifacts=artifacts,
        )
