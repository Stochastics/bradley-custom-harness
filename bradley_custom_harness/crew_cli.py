from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

from dotenv import load_dotenv

from bradley_custom_harness.crew import CrewConfig, CrewOrchestrator


def _resolve_model(cli_model: str | None) -> str | None:
    return (
        cli_model
        or os.environ.get("HARNESS_MODEL")
        or os.environ.get("AGENT_MODEL")
        or os.environ.get("LITELLM_MODEL")
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bch-crew",
        description="Drop a CSV and watch a PM, Data Scientist, and Designer crew turn it into a playable mini-product.",
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        type=Path,
        help="Path to the input CSV file (omit if using --resume, --resume-design, or --resume-review).",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="Resume an incomplete run folder from Stage 2 (if analysis/model missing) or Stage 3.",
    )
    parser.add_argument(
        "--resume-design",
        type=Path,
        help="Resume only Stage 3 (Designer -> index.html) + Stage 4 on an existing run folder.",
    )
    parser.add_argument(
        "--resume-review",
        type=Path,
        help="Run only Stage 4 (QA Reviewer <-> Designer fix loop) on an existing run folder with index.html.",
    )
    parser.add_argument(
        "-m",
        "--model",
        help="Default LiteLLM model for all roles (defaults to $HARNESS_MODEL, $AGENT_MODEL, or $LITELLM_MODEL).",
    )
    parser.add_argument("--pm-model", help="Override model for the Product Manager agent.")
    parser.add_argument("--ds-model", help="Override model for the Data Scientist agent.")
    parser.add_argument("--designer-model", help="Override model for the Designer agent.")
    parser.add_argument("--reviewer-model", help="Override model for the QA Reviewer agent (defaults to PM model).")
    parser.add_argument(
        "--rounds",
        type=int,
        default=3,
        help="Maximum back-and-forth discovery meeting rounds between PM and Data Scientist (default: 3).",
    )
    parser.add_argument(
        "--review-rounds",
        type=int,
        default=2,
        help="Maximum QA Reviewer <-> Designer reflection rounds on index.html (default: 2, 0 to disable).",
    )
    parser.add_argument(
        "--goal",
        default="",
        help="Optional product vibe or constraint (e.g. 'make it slightly unhinged').",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs"),
        help="Directory where isolated run folders are created (default: runs).",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable streaming token output.",
    )
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Auto-approve mutating tool calls (write_file, edit_file, run_command).",
    )
    return parser


def _format_args(args: dict[str, Any]) -> str:
    preview = json.dumps(args, ensure_ascii=False)
    if len(preview) > 120:
        preview = preview[:117] + "..."
    return preview


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = _build_parser()
    args = parser.parse_args(argv)

    default_model = _resolve_model(args.model)
    pm_model = args.pm_model or default_model
    ds_model = args.ds_model or default_model
    designer_model = args.designer_model or default_model

    if not (pm_model and ds_model and designer_model):
        print(
            "Error: no model specified. Pass --model (or --pm-model/--ds-model/--designer-model) "
            "or set HARNESS_MODEL / LITELLM_MODEL.\n"
            "Example:\n"
            "  bch-crew examples/late_night_deploys.csv --model gemini/gemini-2.5-flash -y",
            file=sys.stderr,
        )
        return 2

    if args.resume is None and args.resume_design is None and args.resume_review is None:
        if args.csv_path is None:
            print(
                "Error: provide a csv_path, --resume <run_dir>, --resume-design <run_dir>, or --resume-review <run_dir>.",
                file=sys.stderr,
            )
            return 2
        if not args.csv_path.expanduser().exists():
            print(f"Error: CSV file not found: {args.csv_path}", file=sys.stderr)
            return 1

    stream = not args.no_stream

    def on_stage(title: str) -> None:
        print(f"\n{'=' * 72}\n{title}\n{'=' * 72}", flush=True)

    def on_agent_start(role: str, model: str) -> None:
        print(f"\n[{role} | {model}]\n", flush=True)

    def on_delta(text: str) -> None:
        sys.stdout.write(text)
        sys.stdout.flush()

    def on_agent_end(role: str, reply: str) -> None:
        if stream:
            if reply and not reply.endswith("\n"):
                sys.stdout.write("\n")
                sys.stdout.flush()
        elif reply:
            print(reply, flush=True)

    def on_tool_call(role: str, name: str, tool_args: dict[str, Any]) -> None:
        sys.stderr.write(f"\n[{role}:tool] {name}({_format_args(tool_args)})\n")
        sys.stderr.flush()

    def on_tool_result(role: str, name: str, result: str) -> None:
        first_line = result.splitlines()[0] if result else "(empty)"
        if len(first_line) > 100:
            first_line = first_line[:97] + "..."
        sys.stderr.write(f"[{role}:result:{name}] {first_line}\n")
        sys.stderr.flush()

    def confirm_tool(role: str, name: str, tool_args: dict[str, Any]) -> bool:
        if not sys.stdin.isatty():
            return False
        try:
            answer = input(f"Allow {role} to run {name}? [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False
        return answer in {"y", "yes"}

    config = CrewConfig(
        pm_model=pm_model,
        ds_model=ds_model,
        designer_model=designer_model,
        reviewer_model=args.reviewer_model,
        max_rounds=args.rounds,
        max_review_rounds=args.review_rounds,
        goal=args.goal,
        stream=stream,
        auto_approve=args.yes,
    )

    orchestrator = CrewOrchestrator(
        config,
        on_stage=on_stage,
        on_agent_start=on_agent_start,
        on_delta=on_delta,
        on_agent_end=on_agent_end,
        on_tool_call=on_tool_call,
        on_tool_result=on_tool_result,
        confirm_tool=confirm_tool,
    )

    try:
        if args.resume_review is not None:
            result = orchestrator.run_review_only(args.resume_review)
        elif args.resume is not None:
            result = orchestrator.resume(args.resume)
        elif args.resume_design is not None:
            result = orchestrator.run_design_only(args.resume_design)
        else:
            result = orchestrator.run(args.csv_path, out_dir=args.out_dir)
    except KeyboardInterrupt:
        print("\n[interrupted]", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        return 1

    print(f"\n{'=' * 72}")
    print(f"Run complete! Output folder: {result.run_dir}")
    for name, exists in result.artifacts.items():
        status = "ok" if exists else "missing"
        print(f"  - {name:24s} [{status}]")
    if result.artifacts.get("index.html"):
        print(f"\nRun this to open the dashboard:\n  open {result.run_dir / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
