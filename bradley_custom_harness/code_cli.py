from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import sys
import threading
import time
from typing import Any

from dotenv import load_dotenv

from bradley_custom_harness.code_crew import (
    CODER_SYSTEM_PROMPT,
    CodeCrewConfig,
    CodeCrewOrchestrator,
    capture_changes,
    create_subagent_tool,
    get_git_info,
    run_test_gate,
    snapshot_workspace,
)
from bradley_custom_harness.harness import Harness
from bradley_custom_harness.tools import ToolRegistry, create_default_tools, preview_tool_diff

DEFAULT_CODE_MODEL = "openrouter/openai/gpt-5-mini"

_SPINNER_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
_SPINNER_COLORS = (
    "1;96",  # bright cyan
    "1;95",  # bright magenta
    "1;93",  # bright yellow
    "1;92",  # bright green
    "1;94",  # bright blue
    "1;91",  # bright coral/red
)

_ROLE_VERBS: dict[str, tuple[str, ...]] = {
    "Coder": (
        "Farting...",
        "Clowning about...",
        "Fell asleep... but coding...",
        "Goofing off productively...",
        "Pressing random keys aggressively...",
        "Pretending to look busy...",
        "Googling how to exit vim...",
        "Blaming the last guy (it was me)...",
        "Stealing code from StackOverflow (mentally)...",
        "Staring blankly at line 42...",
        "Eating snacks over the keyboard...",
        "Talking to the rubber duck like a therapist...",
        "Vibe-compiling...",
        "Praying the tests don't notice...",
        "Having a tiny existential crisis...",
        "Bribing the hamsters on the server...",
        "Typing fast so it sounds important...",
        "Hoping nobody reads this git blame...",
        "Caffeina-compiling...",
        "Capping/compiling...",
        "No-cap refactoring...",
        "Cooking (do not disturb)...",
        "Reticulating harnesses...",
        "Wrangling stray semicolons...",
        "Manifesting clean diffs...",
        "Untangling spaghetti...",
        "Herding async cats...",
        "Negotiating with OpenRouter...",
        "Diff-whispering...",
        "Polishing the flux capacitor...",
    ),
    "Reviewer": (
        "Judging your variable names...",
        "Squinting disapprovingly...",
        "Sighing loudly in Staff Engineer...",
        "Nitpicking a missing comma...",
        "Looking for something to complain about...",
        "Clowning on your edge cases...",
        "Fell asleep reading your diff... jk...",
        "Sipping coffee menacingly...",
        "Checking if you actually ran the tests...",
        "Raising one skeptical eyebrow...",
        "Muttering 'interesting choice'...",
        "Checking git blame just in case...",
        "Measuring cyclomatic spiciness...",
        "Stress-testing the vibes...",
        "Checking for off-by-one gremlins...",
    ),
    "Security": (
        "Sniffing for sketchy eval()...",
        "Putting on the tin-foil hat...",
        "Jiggling the doorknob...",
        "Double-checking the deadbolt...",
        "Looking for hardcoded API keys lol...",
        "Imagining a hacker in a hoodie...",
        "Side-eyeing your user inputs...",
        "Trying to break your own code...",
        "Checking if you left the front door open...",
        "Paranoidly auditing everything...",
        "Checking under the couch for secrets...",
        "Testing path traversal shields...",
        "Hunting crash gremlins...",
    ),
    "Researcher": (
        "Spelunking through 47 files...",
        "Playing detective with grep...",
        "Connecting red yarn on the corkboard...",
        "Falling down a codebase rabbit hole...",
        "Reading files with a magnifying glass...",
        "Rummaging through folders...",
        "Stalking function definitions...",
        "Summarizing the chaos...",
    ),
}


class ThinkingSpinner:
    """Animated, color-cycling terminal status spinner while waiting on an LLM response."""

    def __init__(self, stream: Any = None) -> None:
        self._stream = stream or sys.stderr
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._active = False

    def start(self, role: str = "") -> None:
        if not (hasattr(self._stream, "isatty") and self._stream.isatty()):
            return
        with self._lock:
            if self._active:
                return
            self._active = True
            self._stop_event.clear()
            verbs = list(_ROLE_VERBS.get(role) or _ROLE_VERBS["Coder"])
            random.shuffle(verbs)
            colors = list(_SPINNER_COLORS)
            random.shuffle(colors)
            self._thread = threading.Thread(
                target=self._run,
                args=(role, verbs, colors),
                daemon=True,
            )
            self._thread.start()

    def _run(self, role: str, verbs: list[str], colors: list[str]) -> None:
        started = time.monotonic()
        tick = 0
        verb_idx = 0
        next_swap = started + 2.4
        prefix = f"[{role}] " if role else ""
        use_color = _use_color(self._stream)

        while not self._stop_event.is_set():
            now = time.monotonic()
            if now >= next_swap:
                verb_idx = (verb_idx + 1) % len(verbs)
                next_swap = now + 2.4

            frame = _SPINNER_FRAMES[tick % len(_SPINNER_FRAMES)]
            phrase = verbs[verb_idx]
            color = colors[verb_idx % len(colors)]
            elapsed = f"{now - started:.1f}s"

            if use_color:
                line = f"\r\033[2K\033[{color}m{frame} {prefix}{phrase}\033[0m \033[90m({elapsed})\033[0m"
            else:
                line = f"\r{frame} {prefix}{phrase} ({elapsed})"

            try:
                self._stream.write(line)
                self._stream.flush()
            except OSError:
                break

            tick += 1
            self._stop_event.wait(0.1)

    def stop(self) -> None:
        with self._lock:
            if not self._active:
                return
            self._active = False
            self._stop_event.set()
            thread = self._thread
            self._thread = None
        if thread is not None:
            thread.join(timeout=0.3)
        try:
            self._stream.write("\r\033[2K")
            self._stream.flush()
        except OSError:
            pass

# ANSI helpers (disabled automatically when stdout/stderr is not a TTY)
def _use_color(stream: Any = None) -> bool:
    target = stream or sys.stdout
    return hasattr(target, "isatty") and target.isatty() and not os.environ.get("NO_COLOR")


def _c(text: str, code: str, *, stream: Any = None) -> str:
    if not _use_color(stream):
        return text
    return f"\033[{code}m{text}\033[0m"


def _colorize_diff(diff_text: str, *, stream: Any = None) -> str:
    if not _use_color(stream):
        return diff_text
    out: list[str] = []
    for line in diff_text.splitlines():
        if line.startswith("+++") or line.startswith("---"):
            out.append(_c(line, "1;36", stream=stream))
        elif line.startswith("@@"):
            out.append(_c(line, "36", stream=stream))
        elif line.startswith("+"):
            out.append(_c(line, "32", stream=stream))
        elif line.startswith("-"):
            out.append(_c(line, "31", stream=stream))
        else:
            out.append(line)
    return "\n".join(out)


def _load_env_files(cwd: Path) -> None:
    """Load .env from the target workspace first, then fall back to the harness repo .env."""
    local_env = cwd / ".env"
    if local_env.exists():
        load_dotenv(local_env, override=False)
    repo_env = Path(__file__).resolve().parent.parent / ".env"
    if repo_env.exists():
        load_dotenv(repo_env, override=False)


def _resolve_model(cli_model: str | None) -> str:
    return (
        cli_model
        or os.environ.get("BRADLEY_CODE_MODEL")
        or os.environ.get("HARNESS_MODEL")
        or os.environ.get("AGENT_MODEL")
        or os.environ.get("LITELLM_MODEL")
        or DEFAULT_CODE_MODEL
    )


def _format_args(args: dict[str, Any]) -> str:
    preview = json.dumps(args, ensure_ascii=False)
    if len(preview) > 120:
        preview = preview[:117] + "..."
    return preview


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bradley-code",
        description="Bradley's custom coding agent harness (interactive REPL + Coder/Reviewer/Security crew).",
    )
    parser.add_argument(
        "task",
        nargs="?",
        help="Optional task prompt. If provided, runs the full Coder -> Reviewer + Security crew.",
    )
    parser.add_argument(
        "-d",
        "--dir",
        type=Path,
        default=Path.cwd(),
        help="Target workspace directory (default: current directory).",
    )
    parser.add_argument(
        "-m",
        "--model",
        help=f"Default LiteLLM model for all roles (default: $BRADLEY_CODE_MODEL or {DEFAULT_CODE_MODEL}).",
    )
    parser.add_argument("--coder-model", help="Override model for the Coder agent.")
    parser.add_argument("--reviewer-model", help="Override model for the Code Reviewer agent.")
    parser.add_argument("--security-model", help="Override model for the Security & Bugs agent.")
    parser.add_argument("--subagent-model", help="Override model for dynamically spawned subagents.")
    parser.add_argument(
        "--test-cmd",
        default="",
        help="Optional test command to run as a deterministic gate (e.g. 'pytest' or 'npm test').",
    )
    parser.add_argument(
        "--review-rounds",
        type=int,
        default=2,
        help="Maximum Reviewer + Security reflection rounds in crew mode (default: 2).",
    )
    parser.add_argument(
        "--review",
        action="store_true",
        help="Run ONLY the Code Reviewer + Security/Bugs audit on current git diff and exit.",
    )
    parser.add_argument(
        "--solo",
        action="store_true",
        help="With a positional task, run a single Coder agent turn instead of the full multi-agent crew.",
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


def _print_banner(cwd: Path, model: str, tool_count: int, test_cmd: str) -> None:
    is_git, branch, dirty = get_git_info(cwd)
    git_label = f"git: {branch}" + (f", {dirty} modified" if dirty else ", clean") if is_git else "not a git repo"
    title = _c("bradley-code", "1;36")
    print(f"\n┌─ {title} ───────────────────────────────────────────────────────")
    print(f"│ Workspace: {cwd} ({git_label})")
    print(f"│ Model:     {model}")
    print(f"│ Tools:     {tool_count} active (workspace-sandboxed)")
    if test_cmd:
        print(f"│ Test gate: {test_cmd}")
    print("│ Commands:  /crew <task> · /review · /diff · /test · /model · /help · exit")
    print("└───────────────────────────────────────────────────────────────────")


def _print_help() -> None:
    print(
        "\nCommands:\n"
        "  <message>         Chat & code directly with the Coder agent\n"
        "  /crew <task>      Run full Coder -> Test Gate -> Reviewer + Security/Bugs loop\n"
        "  /review [note]    Run read-only Reviewer + Security/Bugs audit on current git diff\n"
        "  /diff             Show current git diff in this workspace\n"
        "  /test [cmd]       Show, set, or run the deterministic test gate command\n"
        "  /model [name]     Show or switch the active model\n"
        "  /tools            List active tools\n"
        "  /clear            Reset conversation history\n"
        "  exit / Ctrl-D     Quit bradley-code"
    )


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    cwd = args.dir.expanduser().resolve()
    if not cwd.is_dir():
        print(f"Error: directory not found: {cwd}", file=sys.stderr)
        return 1

    _load_env_files(cwd)

    base_model = _resolve_model(args.model)
    coder_model = args.coder_model or base_model
    reviewer_model = args.reviewer_model or coder_model
    security_model = args.security_model or reviewer_model
    subagent_model = args.subagent_model or coder_model
    stream = not args.no_stream
    session_state = {"auto_approve": args.yes, "test_cmd": args.test_cmd}
    spinner = ThinkingSpinner(stream=sys.stderr)

    def on_stage(title: str) -> None:
        spinner.stop()
        bar = "─" * 68
        print(f"\n{_c(bar, '36')}\n{_c(title, '1;36')}\n{_c(bar, '36')}", flush=True)

    def on_agent_start(role: str, model: str) -> None:
        spinner.stop()
        badge = _c(f"[{role} | {model}]", "1;35")
        print(f"\n{badge}\n", flush=True)

    def on_delta(text: str) -> None:
        spinner.stop()
        sys.stdout.write(text)
        sys.stdout.flush()

    def on_agent_end(role: str, reply: str) -> None:
        spinner.stop()
        if stream:
            if reply and not reply.endswith("\n"):
                sys.stdout.write("\n")
                sys.stdout.flush()
        elif reply:
            print(reply, flush=True)

    def on_tool_call(role: str, name: str, tool_args: dict[str, Any]) -> None:
        spinner.stop()
        prefix = f"[{role}:tool]" if role else "[tool]"
        sys.stderr.write(f"\n{_c(prefix, '33', stream=sys.stderr)} {name}({_format_args(tool_args)})\n")
        sys.stderr.flush()

    def on_tool_result(role: str, name: str, result: str) -> None:
        spinner.stop()
        first_line = result.splitlines()[0] if result else "(empty)"
        if len(first_line) > 110:
            first_line = first_line[:107] + "..."
        prefix = f"[{role}:result:{name}]" if role else f"[result:{name}]"
        sys.stderr.write(f"{_c(prefix, '90', stream=sys.stderr)} {first_line}\n")
        sys.stderr.flush()

    def confirm_tool(role: str, name: str, tool_args: dict[str, Any]) -> bool:
        spinner.stop()
        if session_state["auto_approve"]:
            return True
        if not sys.stdin.isatty():
            return False

        if name in {"edit_file", "write_file"}:
            diff = preview_tool_diff(cwd, name, tool_args, strict_workspace=True)
            if diff:
                sys.stderr.write("\n" + _colorize_diff(diff, stream=sys.stderr) + "\n")
                sys.stderr.flush()
        elif name == "run_command":
            cmd = tool_args.get("command", "")
            sys.stderr.write(f"\n{_c('$ ' + str(cmd), '1;33', stream=sys.stderr)}\n")
            sys.stderr.flush()

        label = f"{role} wants to run {name}" if role else f"Allow {name}"
        try:
            answer = input(f"{label}? [y/N/a(ll)]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False
        if answer in {"a", "all"}:
            session_state["auto_approve"] = True
            return True
        return answer in {"y", "yes"}

    def on_subagent_start(role: str, model: str, task: str) -> None:
        spinner.stop()
        short = task if len(task) <= 90 else task[:87] + "..."
        sys.stderr.write(f"\n{_c(f'↳ [{role} | {model}]', '1;34', stream=sys.stderr)} {short}\n")
        sys.stderr.flush()

    def on_subagent_end(role: str, reply: str) -> None:
        spinner.stop()
        sys.stderr.write(f"{_c(f'↵ [{role} done — {len(reply)} chars]', '34', stream=sys.stderr)}\n")
        sys.stderr.flush()

    def build_coder_tools() -> ToolRegistry:
        base = create_default_tools(cwd=cwd, strict_workspace=True)
        return ToolRegistry(
            [
                *base.list_tools(),
                create_subagent_tool(
                    cwd,
                    lambda: subagent_model,
                    strict_workspace=True,
                    on_subagent_start=on_subagent_start,
                    on_subagent_end=on_subagent_end,
                    on_tool_call=on_tool_call,
                    on_tool_result=on_tool_result,
                    on_wait_start=lambda role: spinner.start(role),
                    on_wait_end=lambda _role: spinner.stop(),
                ),
            ]
        )

    def make_orchestrator() -> CodeCrewOrchestrator:
        config = CodeCrewConfig(
            coder_model=coder_model,
            reviewer_model=reviewer_model,
            security_model=security_model,
            subagent_model=subagent_model,
            test_cmd=session_state["test_cmd"],
            max_review_rounds=args.review_rounds,
            stream=stream,
            auto_approve=session_state["auto_approve"],
            strict_workspace=True,
        )
        return CodeCrewOrchestrator(
            cwd=cwd,
            config=config,
            on_stage=on_stage,
            on_agent_start=on_agent_start,
            on_delta=on_delta,
            on_agent_end=on_agent_end,
            on_tool_call=on_tool_call,
            on_tool_result=on_tool_result,
            confirm_tool=confirm_tool,
            on_wait_start=lambda role: spinner.start(role),
            on_wait_end=lambda _role: spinner.stop(),
        )

    def print_crew_summary(result: Any) -> None:
        rev = _c("APPROVED", "1;32") if result.reviewer_approved else _c("CHANGES REQUESTED", "1;33")
        sec = _c("APPROVED", "1;32") if result.security_approved else _c("ISSUES FLAGGED", "1;31")
        print(f"\n{'─' * 68}")
        if result.tests_passed is not None:
            tst = _c("PASS", "1;32") if result.tests_passed else _c("FAIL", "1;31")
            print(f"  Tests:    {tst}")
        print(f"  Reviewer: {rev}")
        print(f"  Security: {sec}")
        print(f"  Rounds:   {result.rounds_completed}")
        print(f"{'─' * 68}")

    # Mode 1: --review (audit current diff and exit)
    if args.review:
        try:
            result = make_orchestrator().run_review_only(context=args.task or "")
            print_crew_summary(result)
            return 0 if (result.reviewer_approved and result.security_approved) else 1
        except KeyboardInterrupt:
            print("\n[interrupted]", file=sys.stderr)
            return 130
        except Exception as exc:
            print(f"\nError: {exc}", file=sys.stderr)
            return 1

    # Mode 2: One-shot positional task
    if args.task is not None:
        try:
            if args.solo:
                tools = build_coder_tools()
                solo = Harness(
                    model=coder_model,
                    system_prompt=CODER_SYSTEM_PROMPT,
                    tools=tools,
                    max_steps=16,
                    max_tokens=12288,
                )
                reply = solo.send(
                    f"Workspace:\n{snapshot_workspace(cwd)}\n\nTask:\n{args.task}",
                    stream=stream,
                    on_delta=on_delta if stream else None,
                    on_tool_call=lambda n, a: on_tool_call("", n, a),
                    on_tool_result=lambda n, r: on_tool_result("", n, r),
                    confirm_tool=lambda n, a: confirm_tool("", n, a),
                    on_wait_start=lambda: spinner.start("Coder"),
                    on_wait_end=spinner.stop,
                )
                on_agent_end("", reply)
                return 0
            result = make_orchestrator().run_task(args.task)
            print_crew_summary(result)
            return 0
        except KeyboardInterrupt:
            print("\n[interrupted]", file=sys.stderr)
            return 130
        except Exception as exc:
            print(f"\nError: {exc}", file=sys.stderr)
            return 1

    # Mode 3: Interactive REPL (like `agy` / Claude Code)
    tools = build_coder_tools()
    harness = Harness(
        model=coder_model,
        system_prompt=f"{CODER_SYSTEM_PROMPT}\n\nInitial workspace snapshot:\n{snapshot_workspace(cwd)}",
        tools=tools,
        max_steps=16,
        max_tokens=12288,
    )
    _print_banner(cwd, coder_model, len(tools.list_tools()), session_state["test_cmd"])

    while True:
        try:
            user_input = input(_c("\nbradley-code> ", "1;36")).strip()
        except EOFError:
            print()
            return 0
        except KeyboardInterrupt:
            print("\n(Use 'exit' or Ctrl-D to quit)")
            continue

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            return 0
        if user_input == "/help":
            _print_help()
            continue
        if user_input == "/clear":
            harness.reset()
            print("Conversation cleared.")
            continue
        if user_input == "/tools":
            for tool in tools.list_tools():
                tag = " [confirm]" if tool.requires_confirmation else ""
                print(f"  - {tool.name}{tag}: {tool.description}")
            continue
        if user_input == "/diff":
            print(_colorize_diff(capture_changes(cwd)))
            continue
        if user_input.startswith("/test"):
            parts = user_input.split(maxsplit=1)
            if len(parts) == 2 and parts[1].strip():
                session_state["test_cmd"] = parts[1].strip()
                print(f"Test gate set to: {session_state['test_cmd']}")
            if session_state["test_cmd"]:
                _, report = run_test_gate(cwd, session_state["test_cmd"])
                print(report)
            else:
                print("No test command set. Usage: /test pytest")
            continue
        if user_input.startswith("/model"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                print(f"Coder: {coder_model} | Reviewer: {reviewer_model} | Security: {security_model}")
            else:
                new_model = parts[1].strip()
                coder_model = new_model
                reviewer_model = new_model
                security_model = new_model
                subagent_model = new_model
                harness.model = new_model
                print(f"Switched all roles to: {new_model}")
            continue
        if user_input.startswith("/review"):
            note = user_input[len("/review"):].strip()
            try:
                result = make_orchestrator().run_review_only(context=note)
                print_crew_summary(result)
            except KeyboardInterrupt:
                print("\n[interrupted]")
            except Exception as exc:
                print(f"\nError: {exc}", file=sys.stderr)
            continue
        if user_input.startswith("/crew"):
            task_text = user_input[len("/crew"):].strip()
            if not task_text:
                print("Usage: /crew <task description>")
                continue
            try:
                result = make_orchestrator().run_task(task_text)
                print_crew_summary(result)
            except KeyboardInterrupt:
                print("\n[interrupted]")
            except Exception as exc:
                print(f"\nError: {exc}", file=sys.stderr)
            continue

        try:
            reply = harness.send(
                user_input,
                stream=stream,
                on_delta=on_delta if stream else None,
                on_tool_call=lambda n, a: on_tool_call("", n, a),
                on_tool_result=lambda n, r: on_tool_result("", n, r),
                confirm_tool=lambda n, a: confirm_tool("", n, a),
                on_wait_start=lambda: spinner.start("Coder"),
                on_wait_end=spinner.stop,
            )
            on_agent_end("", reply)
        except KeyboardInterrupt:
            print("\n[interrupted]")
        except Exception as exc:
            print(f"\nError: {exc}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
