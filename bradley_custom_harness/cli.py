import argparse
import os
import sys

from dotenv import load_dotenv

from bradley_custom_harness.harness import DEFAULT_SYSTEM_PROMPT, Harness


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
    return parser


def _print_delta(text: str) -> None:
    sys.stdout.write(text)
    sys.stdout.flush()


def _run_turn(harness: Harness, prompt: str, *, stream: bool) -> None:
    if stream:
        harness.send(prompt, stream=True, on_delta=_print_delta)
        sys.stdout.write("\n")
        sys.stdout.flush()
    else:
        reply = harness.send(prompt, stream=False)
        print(reply)


def _run_repl(harness: Harness, *, stream: bool) -> int:
    print(f"bradley-custom-harness ({harness.model})")
    print("Commands: /clear, /model <name>, exit")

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
        if user_input.startswith("/model"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                print(f"Current model: {harness.model}")
            else:
                harness.model = parts[1].strip()
                print(f"Switched model to: {harness.model}")
            continue

        try:
            _run_turn(harness, user_input, stream=stream)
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

    harness = Harness(model=model, system_prompt=args.system)
    stream = not args.no_stream

    if args.prompt is not None:
        try:
            _run_turn(harness, args.prompt, stream=stream)
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        return 0

    return _run_repl(harness, stream=stream)


if __name__ == "__main__":
    raise SystemExit(main())
