import argparse
import json
import os
import sys
from typing import Any

from dotenv import load_dotenv

from bradley_custom_harness.harness import DEFAULT_SYSTEM_PROMPT, Harness
from bradley_custom_harness.tools import create_default_tools


def _resolve_model(cli_model: str | None) -> str | None:
    return (
        cli_model
        or os.environ.get("HARNESS_MODEL")
        or os.environ.get("AGENT_MODEL")
        or os.environ.get("LITELLM_MODEL")
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bradley-custom-harness",
        description="A minimal, model-agnostic CLI agentic harness.",
    )
    parser.add_argument(
        "-m",
        "--model",
        help="LiteLLM model name (e.g. openai/gpt-4o, anthropic/claude-sonnet-4-5, gemini/gemini-2.5-flash). "
        "Defaults to $HARNESS_MODEL, $AGENT_MODEL, or $LITELLM_MODEL.",
    )
    parser.add_argument(
        "-s",
        "--system",
        default=DEFAULT_SYSTEM_PROMPT,
        help="Custom system prompt.",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        help="Run a single prompt and exit instead of starting the interactive REPL.",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable streaming output.",
    )
    parser.add_argument(
        "--no-tools",
        action="store_true",
        help="Disable built-in file and shell tools (pure chat mode).",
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


def _print_delta(text: str) -> None:
    sys.stdout.write(text)
    sys.stdout.flush()


def _on_tool_call(name: str, args: dict[str, Any]) -> None:
    sys.stderr.write(f"\n[tool] {name}({_format_args(args)})\n")
    sys.stderr.flush()


def _on_tool_result(name: str, result: str) -> None:
    first_line = result.splitlines()[0] if result else "(empty)"
    if len(first_line) > 100:
        first_line = first_line[:97] + "..."
    sys.stderr.write(f"[result:{name}] {first_line}\n")
    sys.stderr.flush()


def _confirm_tool(name: str, args: dict[str, Any]) -> bool:
    if not sys.stdin.isatty():
        return False
    try:
        answer = input(f"Allow {name}? [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer in {"y", "yes"}


def _run_turn(
    harness: Harness,
    prompt: str,
    *,
    stream: bool,
    auto_approve: bool,
) -> None:
    confirm = None if auto_approve else _confirm_tool
    if stream:
        reply = harness.send(
            prompt,
            stream=True,
            on_delta=_print_delta,
            on_tool_call=_on_tool_call,
            on_tool_result=_on_tool_result,
            confirm_tool=confirm,
        )
        if reply:
            sys.stdout.write("\n")
            sys.stdout.flush()
    else:
        reply = harness.send(
            prompt,
            stream=False,
            on_tool_call=_on_tool_call,
            on_tool_result=_on_tool_result,
            confirm_tool=confirm,
        )
        if reply:
            print(reply)


def _run_repl(harness: Harness, *, stream: bool, auto_approve: bool) -> int:
    tool_count = len(harness.tools.list_tools()) if harness.tools else 0
    print(f"bradley-custom-harness ({harness.model}) — {tool_count} tools active")
    print("Commands: /tools, /clear, /model <name>, exit")

    while True:
        try:
            user_input = input("\n> ").strip()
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
        if user_input == "/clear":
            harness.reset()
            print("Conversation cleared.")
            continue
        if user_input == "/tools":
            if not harness.tools or not harness.tools.list_tools():
                print("No tools enabled.")
            else:
                for tool in harness.tools.list_tools():
                    confirm_tag = " [confirm]" if tool.requires_confirmation else ""
                    print(f"  - {tool.name}{confirm_tag}: {tool.description}")
            continue
        if user_input.startswith("/model"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                print(f"Current model: {harness.model}")
            else:
                harness.model = parts[1].strip()
                print(f"Switched model to: {harness.model}")
            continue

        try:
            _run_turn(harness, user_input, stream=stream, auto_approve=auto_approve)
        except KeyboardInterrupt:
            print("\n[interrupted]")
        except Exception as exc:
            print(f"\nError: {exc}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = _build_parser()
    args = parser.parse_args(argv)

    model = _resolve_model(args.model)
    if not model:
        print(
            "Error: no model specified. Pass --model or set HARNESS_MODEL / LITELLM_MODEL.\n"
            "Examples:\n"
            "  bradley-custom-harness --model openai/gpt-4o\n"
            "  bradley-custom-harness --model anthropic/claude-sonnet-4-5\n"
            "  bradley-custom-harness --model gemini/gemini-2.5-flash",
            file=sys.stderr,
        )
        return 2

    tools = None if args.no_tools else create_default_tools()
    harness = Harness(model=model, system_prompt=args.system, tools=tools)
    stream = not args.no_stream

    if args.prompt is not None:
        try:
            _run_turn(harness, args.prompt, stream=stream, auto_approve=args.yes)
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        return 0

    return _run_repl(harness, stream=stream, auto_approve=args.yes)


if __name__ == "__main__":
    raise SystemExit(main())
