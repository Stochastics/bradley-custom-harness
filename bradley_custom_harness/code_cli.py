from __future__ import annotations

import argparse
import codecs
import json
import os
from pathlib import Path
import random
import select
import shutil
import sys
import threading
import time
from typing import Any

try:
    import termios
    import tty
except ImportError:  # pragma: no cover (non-POSIX fallback)
    termios = None  # type: ignore[assignment]
    tty = None  # type: ignore[assignment]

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
USER_CONFIG_PATH = Path.home() / ".bradley-code.json"

MODEL_PRESETS: tuple[tuple[str, str, str], ...] = (
    ("openrouter/openai/gpt-5-mini", "GPT-5 Mini", "balanced · reasoning"),
    ("openrouter/google/gemini-2.5-flash", "Gemini 2.5 Flash", "super fast · cheap"),
    ("openrouter/openai/gpt-4o-mini", "GPT-4o Mini", "fast · cheap"),
    ("openrouter/anthropic/claude-sonnet-4.5", "Claude Sonnet 4.5", "top coding quality"),
    ("openrouter/anthropic/claude-opus-4.5", "Claude Opus 4.5", "heavyweight reasoning"),
    ("openrouter/openai/gpt-5", "GPT-5", "flagship OpenAI"),
    ("openrouter/deepseek/deepseek-v3.2", "DeepSeek v3.2", "budget · strong Python"),
    ("openrouter/mistralai/mistral-large-4-0", "Mistral Large 4.0", "fast · crisp specs"),
)
_CUSTOM_SENTINEL = "__custom__"
_ROLE_TARGETS = {"all", "coder", "reviewer", "security", "subagent"}

SLASH_COMMANDS: tuple[tuple[str, str, bool], ...] = (
    ("/model", "Switch model (arrow-key picker)", False),
    ("/crew", "Run Coder -> Tests -> Reviewer + Security", True),
    ("/review", "Audit current git diff (Reviewer + Security)", False),
    ("/diff", "Show current git diff", False),
    ("/test", "Set or run test gate command", True),
    ("/tools", "List active tools", False),
    ("/clear", "Reset conversation history", False),
    ("/help", "Show all commands", False),
)


def _terminal_cols() -> int:
    try:
        return max(40, shutil.get_terminal_size((80, 24)).columns)
    except Exception:
        return 80


def _clip(text: str, max_len: int) -> str:
    if max_len <= 0:
        return ""
    if len(text) <= max_len:
        return text
    if max_len <= 1:
        return text[:max_len]
    return text[: max_len - 1] + "…"


def _filter_slash_commands(raw_buf: str) -> list[tuple[str, str, bool]]:
    """Return slash commands matching the current buffer (accepts `/` or `\\` prefix)."""
    if not raw_buf or raw_buf[0] not in ("/", "\\"):
        return []
    # Hide command palette once user starts typing arguments after a space
    if " " in raw_buf:
        return []
    query = "/" + raw_buf[1:].lower()
    return [item for item in SLASH_COMMANDS if item[0].startswith(query)]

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


def _load_user_config(config_path: Path | None = None) -> dict[str, str]:
    path = config_path or USER_CONFIG_PATH
    try:
        if not path.exists():
            return {}
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {str(k): str(v) for k, v in raw.items() if isinstance(v, str) and v.strip()}
    except Exception:
        pass
    return {}


def _save_user_config(updates: dict[str, str], config_path: Path | None = None) -> None:
    path = config_path or USER_CONFIG_PATH
    data = _load_user_config(path)
    data.update({k: v for k, v in updates.items() if v.strip()})
    try:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    except OSError:
        pass


def _resolve_model(cli_model: str | None, saved_default: str | None = None) -> str:
    return (
        cli_model
        or os.environ.get("BRADLEY_CODE_MODEL")
        or os.environ.get("HARNESS_MODEL")
        or os.environ.get("AGENT_MODEL")
        or os.environ.get("LITELLM_MODEL")
        or saved_default
        or DEFAULT_CODE_MODEL
    )


def _read_key_posix(fd: int) -> str:
    """Read a single keypress (handling arrow keys vs plain Esc) from a raw POSIX TTY."""
    ch = os.read(fd, 1)
    if not ch:
        return "cancel"
    if ch in (b"\r", b"\n"):
        return "enter"
    if ch in (b"\x03", b"\x04", b"q", b"Q"):
        return "cancel"
    if ch == b"k":
        return "up"
    if ch == b"j":
        return "down"
    if b"1" <= ch <= b"9":
        return f"num:{int(ch.decode('ascii'))}"
    if ch == b"\x1b":
        ready, _, _ = select.select([fd], [], [], 0.05)
        if not ready:
            return "cancel"
        seq = os.read(fd, 2)
        if seq in (b"[A", b"OA"):
            return "up"
        if seq in (b"[B", b"OB"):
            return "down"
        return "other"
    return "other"


def select_model_interactive(
    current_model: str,
    *,
    role_label: str = "all roles",
    presets: tuple[tuple[str, str, str], ...] = MODEL_PRESETS,
    stream: Any = None,
) -> str | None:
    """Interactive arrow-key model selector (with numbered fallback for non-TTY)."""
    out = stream or sys.stdout
    options: list[tuple[str, str, str]] = list(presets)
    # Include current model at top if it's a custom model not in presets
    preset_ids = {m[0] for m in options}
    if current_model and current_model not in preset_ids:
        options.insert(0, (current_model, current_model, "current custom"))
    options.append((_CUSTOM_SENTINEL, "Custom model...", "type any LiteLLM model ID"))

    selected = 0
    for i, (mid, _, _) in enumerate(options):
        if mid == current_model:
            selected = i
            break

    is_tty = (
        termios is not None
        and tty is not None
        and hasattr(sys.stdin, "isatty")
        and sys.stdin.isatty()
        and hasattr(out, "isatty")
        and out.isatty()
    )

    if not is_tty:
        print(f"\nSelect model for {role_label} (current: {current_model}):", file=out)
        for idx, (mid, label, tag) in enumerate(options, start=1):
            marker = "*" if mid == current_model else " "
            suffix = f" ({tag})" if tag else ""
            print(f"  {marker} {idx}. {label}{suffix}", file=out)
        try:
            choice = input("Pick number (or Enter to cancel): ").strip()
        except (EOFError, KeyboardInterrupt):
            return None
        if not choice:
            return None
        if choice.isdigit():
            pos = int(choice) - 1
            if 0 <= pos < len(options):
                picked_id = options[pos][0]
            else:
                return None
        else:
            return choice
    else:
        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        rendered_lines = 0

        def _render() -> None:
            nonlocal rendered_lines
            cols = _terminal_cols()
            max_w = cols - 1
            if rendered_lines > 0:
                out.write(f"\033[{rendered_lines}A\r\033[J")

            lines_to_draw: list[str] = []
            hdr_plain = _clip(
                f"Select model for {role_label} (↑/↓ move · Enter select · 1-9 · Esc cancel)",
                max_w,
            )
            lines_to_draw.append(_c(hdr_plain, "1;36", stream=out))

            for idx, (mid, label, tag) in enumerate(options):
                is_cur = mid == current_model
                is_sel = idx == selected
                prefix_plain = f" {'❯' if is_sel else ' '} {'●' if is_cur else ' '} {idx + 1}. "
                rem = max_w - len(prefix_plain)
                name_w = min(20, max(10, rem))
                label_clipped = _clip(label, name_w).ljust(name_w)
                tag_budget = max(0, rem - name_w - 1)
                tag_str = _clip(f"[{tag}]", tag_budget) if tag_budget >= 4 else ""

                pointer = _c("❯", "1;96", stream=out) if is_sel else " "
                active_dot = _c("●", "1;32", stream=out) if is_cur else " "
                num_str = _c(f"{idx + 1}.", "90", stream=out)
                name_fmt = _c(label_clipped, "1;96" if is_sel else "0", stream=out)
                tag_fmt = _c(tag_str, "33" if is_sel else "90", stream=out) if tag_str else ""
                sep = " " if tag_fmt else ""
                lines_to_draw.append(f" {pointer} {active_dot} {num_str} {name_fmt}{sep}{tag_fmt}")

            cur_mid = options[selected][0]
            footer_text = (
                "   Enter any LiteLLM model ID (saved to ~/.bradley-code.json)"
                if cur_mid == _CUSTOM_SENTINEL
                else f"   ID: {cur_mid}  (saved to ~/.bradley-code.json)"
            )
            lines_to_draw.append(_c(_clip(footer_text, max_w), "90", stream=out))

            for line in lines_to_draw:
                out.write(f"\r\033[2K{line}\r\n")
            out.flush()
            rendered_lines = len(lines_to_draw)

        picked_id: str | None = None
        try:
            out.write("\r\n\033[?25l")
            out.flush()
            tty.setcbreak(fd)
            _render()
            while True:
                key = _read_key_posix(fd)
                if key == "up":
                    selected = (selected - 1) % len(options)
                    _render()
                elif key == "down":
                    selected = (selected + 1) % len(options)
                    _render()
                elif key == "enter":
                    picked_id = options[selected][0]
                    break
                elif key.startswith("num:"):
                    num = int(key.split(":", 1)[1]) - 1
                    if 0 <= num < len(options):
                        picked_id = options[num][0]
                        break
                elif key == "cancel":
                    picked_id = None
                    break
        except KeyboardInterrupt:
            picked_id = None
        finally:
            if rendered_lines > 0:
                out.write(f"\033[{rendered_lines}A\r\033[J")
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
            out.write("\033[?25h")
            out.flush()

    if picked_id is None:
        return None
    if picked_id == _CUSTOM_SENTINEL:
        try:
            custom = input(_c("Custom LiteLLM model ID: ", "1;36")).strip()
        except (EOFError, KeyboardInterrupt):
            return None
        return custom or None
    return picked_id


def read_repl_line(
    prompt_plain: str,
    history: list[str],
    *,
    stream: Any = None,
) -> str:
    """Interactive REPL prompt with live early-preview slash command dropdown on `/` or `\\`."""
    out = stream or sys.stdout
    is_tty = (
        termios is not None
        and tty is not None
        and hasattr(sys.stdin, "isatty")
        and sys.stdin.isatty()
        and hasattr(out, "isatty")
        and out.isatty()
    )
    if not is_tty:
        return input(_c(f"\n{prompt_plain}", "1;36", stream=out))

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    decoder = codecs.getincrementaldecoder("utf-8")("replace")

    buf = ""
    cursor = 0
    menu_idx = 0
    menu_dismissed = False
    hist_idx = len(history)
    saved_draft = ""
    prev_cursor_row = 0

    def _current_matches() -> list[tuple[str, str, bool]]:
        if menu_dismissed:
            return []
        return _filter_slash_commands(buf)

    def _draw(show_menu: bool = True) -> None:
        nonlocal prev_cursor_row, menu_idx
        cols = _terminal_cols()
        max_w = cols - 1
        prompt_len = len(prompt_plain)

        if prev_cursor_row > 0:
            out.write(f"\033[{prev_cursor_row}A")
        out.write("\r\033[J")

        # Render prompt + current input buffer
        out.write(_c(prompt_plain, "1;36", stream=out) + buf)

        matches = _current_matches() if show_menu else []
        # Only draw inline dropdown when prompt fits on one row so cursor math stays exact
        if matches and (prompt_len + len(buf)) < max_w:
            if menu_idx >= len(matches):
                menu_idx = 0
            for i, (cmd, desc, _needs_arg) in enumerate(matches):
                is_sel = i == menu_idx
                prefix = "  ❯ " if is_sel else "    "
                cmd_col = f"{cmd:<9}"
                desc_budget = max(0, max_w - len(prefix) - len(cmd_col) - 1)
                desc_clipped = _clip(desc, desc_budget)
                if is_sel:
                    row = f"  {_c('❯', '1;96', stream=out)} {_c(cmd_col, '1;96', stream=out)} {_c(desc_clipped, '33', stream=out)}"
                else:
                    row = f"    {_c(cmd_col, '0', stream=out)} {_c(desc_clipped, '90', stream=out)}"
                out.write(f"\r\n\033[2K{row}")
            # Move cursor back up to the prompt line and exact horizontal offset
            out.write(f"\033[{len(matches)}A")
            col_pos = prompt_len + cursor
            out.write(f"\r\033[{col_pos}C" if col_pos > 0 else "\r")
            prev_cursor_row = 0
        else:
            total_pos = prompt_len + len(buf)
            end_row = total_pos // cols
            cur_pos = prompt_len + cursor
            cur_row = cur_pos // cols
            cur_col = cur_pos % cols
            if end_row > cur_row:
                out.write(f"\033[{end_row - cur_row}A")
            out.write(f"\r\033[{cur_col}C" if cur_col > 0 else "\r")
            prev_cursor_row = cur_row

        out.flush()

    try:
        out.write("\r\n")
        out.flush()
        tty.setcbreak(fd)
        _draw()

        while True:
            raw = os.read(fd, 1)
            if not raw:
                raise EOFError

            # Ctrl-D on empty line -> EOF
            if raw == b"\x04":
                if not buf:
                    _draw(show_menu=False)
                    out.write("\r\n")
                    out.flush()
                    raise EOFError
                continue

            # Ctrl-C -> KeyboardInterrupt
            if raw == b"\x03":
                _draw(show_menu=False)
                out.write("\r\n")
                out.flush()
                raise KeyboardInterrupt

            # Enter
            if raw in (b"\r", b"\n"):
                matches = _current_matches()
                if matches:
                    cmd, _desc, needs_arg = matches[menu_idx]
                    if needs_arg:
                        buf = f"{cmd} "
                        cursor = len(buf)
                        menu_dismissed = True
                        _draw(show_menu=False)
                        continue
                    buf = cmd
                    cursor = len(buf)
                _draw(show_menu=False)
                out.write("\r\n")
                out.flush()
                return buf

            # Tab -> autocomplete highlighted slash command
            if raw == b"\t":
                matches = _current_matches()
                if matches:
                    cmd, _desc, needs_arg = matches[menu_idx]
                    buf = f"{cmd} " if needs_arg else cmd
                    cursor = len(buf)
                    menu_idx = 0
                    if needs_arg:
                        menu_dismissed = True
                    _draw()
                continue

            # Backspace / Delete
            if raw in (b"\x7f", b"\x08"):
                if cursor > 0:
                    buf = buf[: cursor - 1] + buf[cursor:]
                    cursor -= 1
                    menu_idx = 0
                    if not buf:
                        menu_dismissed = False
                    _draw()
                continue

            # Ctrl-A (start of line) / Ctrl-E (end) / Ctrl-U (clear line)
            if raw == b"\x01":
                cursor = 0
                _draw()
                continue
            if raw == b"\x05":
                cursor = len(buf)
                _draw()
                continue
            if raw == b"\x15":
                buf = ""
                cursor = 0
                menu_idx = 0
                menu_dismissed = False
                _draw()
                continue

            # Escape sequences (arrows / plain Esc)
            if raw == b"\x1b":
                ready, _, _ = select.select([fd], [], [], 0.05)
                if not ready:
                    # Plain Esc dismisses slash preview
                    if _current_matches():
                        menu_dismissed = True
                        _draw(show_menu=False)
                    continue
                seq = os.read(fd, 2)
                if seq in (b"[A", b"OA"):  # Up
                    matches = _current_matches()
                    if matches:
                        menu_idx = (menu_idx - 1) % len(matches)
                        _draw()
                    elif history:
                        if hist_idx == len(history):
                            saved_draft = buf
                        if hist_idx > 0:
                            hist_idx -= 1
                            buf = history[hist_idx]
                            cursor = len(buf)
                            menu_dismissed = True
                            _draw(show_menu=False)
                elif seq in (b"[B", b"OB"):  # Down
                    matches = _current_matches()
                    if matches:
                        menu_idx = (menu_idx + 1) % len(matches)
                        _draw()
                    elif history and hist_idx < len(history):
                        hist_idx += 1
                        buf = saved_draft if hist_idx == len(history) else history[hist_idx]
                        cursor = len(buf)
                        menu_dismissed = True
                        _draw(show_menu=False)
                elif seq in (b"[D", b"OD"):  # Left
                    if cursor > 0:
                        cursor -= 1
                        _draw()
                elif seq in (b"[C", b"OC"):  # Right
                    if cursor < len(buf):
                        cursor += 1
                        _draw()
                continue

            # Ignore other non-printable control chars
            if raw[0] < 32:
                continue

            text = decoder.decode(raw)
            if not text:
                continue
            buf = buf[:cursor] + text + buf[cursor:]
            cursor += len(text)
            menu_idx = 0
            if buf in ("/", "\\"):
                menu_dismissed = False
            _draw()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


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


_BANNER_BRADLEY: tuple[tuple[str, str], ...] = (
    ("██████╗ ██████╗  █████╗ ██████╗ ██╗     ███████╗██╗   ██╗", "1;38;5;198"),
    ("██╔══██╗██╔══██╗██╔══██╗██╔══██╗██║     ██╔════╝╚██╗ ██╔╝", "1;38;5;205"),
    ("██████╔╝██████╔╝███████║██║  ██║██║     █████╗   ╚████╔╝ ", "1;38;5;209"),
    ("██╔══██╗██╔══██╗██╔══██║██║  ██║██║     ██╔══╝    ╚██╔╝  ", "1;38;5;215"),
    ("██████╔╝██║  ██║██║  ██║██████╔╝███████╗███████╗   ██║   ", "1;38;5;221"),
    ("╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═╝╚═════╝ ╚══════╝╚══════╝   ╚═╝   ", "38;5;227"),
)

_BANNER_CODE: tuple[tuple[str, str], ...] = (
    (" ██████╗ ██████╗ ██████╗ ███████╗", "1;38;5;51"),
    ("██╔════╝██╔═══██╗██╔══██╗██╔════╝", "1;38;5;45"),
    ("██║     ██║   ██║██║  ██║█████╗  ", "1;38;5;39"),
    ("██║     ██║   ██║██║  ██║██╔══╝  ", "1;38;5;75"),
    ("╚██████╗╚██████╔╝██████╔╝███████╗", "1;38;5;141"),
    (" ╚═════╝ ╚═════╝ ╚═════╝ ╚══════╝", "38;5;177"),
)


def _print_banner(cwd: Path, model: str, tool_count: int, test_cmd: str) -> None:
    is_git, branch, dirty = get_git_info(cwd)
    git_label = f"git: {branch}" + (f", {dirty} modified" if dirty else ", clean") if is_git else "not a git repo"
    cols = _terminal_cols()

    # Compact fallback for very narrow split panes
    if cols < 67:
        print(f"\n{_c('▓▓▓ BRADLEY CODE ▓▓▓', '1;38;5;198')} {_c('v0.1', '38;5;51')}")
        print(f"  DIR:   {_clip(f'{cwd} ({git_label})', max(20, cols - 10))}")
        print(f"  MODEL: {_clip(model, max(20, cols - 10))}")
        print(f"  TIPS:  Type / for menu · /model · /crew <task>")
        return

    inner = 63
    border_col = "38;5;99"
    vbar = _c("║", border_col)

    def _box_line(colored_body: str, plain_len: int) -> str:
        pad = max(0, inner - plain_len)
        return f"{vbar}{colored_body}{' ' * pad}{vbar}"

    def _info_row(label: str, value: str, label_color: str, val_color: str = "0") -> str:
        prefix = f"  {label:<6} "
        clipped = _clip(value, inner - len(prefix) - 1)
        body = f"  {_c(f'{label:<6}', label_color)} {_c(clipped, val_color)}"
        return _box_line(body, len(prefix) + len(clipped))

    top = _c(f"╔{'═' * inner}╗", border_col)
    mid = _c(f"╠{'═' * inner}╣", border_col)
    bot = _c(f"╚{'═' * inner}╝", border_col)

    # Top retro scanline bar (centered symmetrically inside inner=63)
    scan_l = _c("▓▓▓", "38;5;198") + _c("▒▒▒", "38;5;209") + _c("░░░", "38;5;221")
    scan_r = _c("░░░", "38;5;51") + _c("▒▒▒", "38;5;39") + _c("▓▓▓", "38;5;141")
    tag_plain = "  ✦  RETRO TERMINAL AGENT  ✦  "
    scan_total = 9 + len(tag_plain) + 9
    scan_pad_l = (inner - scan_total) // 2
    scan_pad_r = inner - scan_total - scan_pad_l
    scan_row = f"{vbar}{' ' * scan_pad_l}{scan_l}{_c(tag_plain, '1;38;5;221')}{scan_r}{' ' * scan_pad_r}{vbar}"

    home_str = str(Path.home())
    cwd_display = str(cwd)
    if cwd_display.startswith(home_str):
        cwd_display = "~" + cwd_display[len(home_str):]

    lines: list[str] = ["", top, scan_row, _box_line("", 0)]

    # BRADLEY (57 chars -> 3 left + 57 + 3 right = 63)
    for art, col in _BANNER_BRADLEY:
        lines.append(_box_line(f"   {_c(art, col)}", 3 + len(art)))

    lines.append(_box_line("", 0))

    # CODE (33 chars -> 15 left + 33 + 15 right = 63)
    for art, col in _BANNER_CODE:
        left_pad = (inner - len(art)) // 2
        lines.append(_box_line(f"{' ' * left_pad}{_c(art, col)}", left_pad + len(art)))

    lines.append(_box_line("", 0))
    lines.append(mid)
    lines.append(_info_row("DIR", f"{cwd_display} ({git_label})", "1;38;5;51"))
    lines.append(_info_row("MODEL", model, "1;38;5;205", "1;38;5;221"))
    lines.append(_info_row("CREW", f"Coder · Reviewer · Security · Subagents ({tool_count} tools)", "1;38;5;45", "38;5;250"))
    if test_cmd:
        lines.append(_info_row("TEST", test_cmd, "1;38;5;141", "38;5;250"))
    lines.append(_info_row("TIPS", "Type / for menu · /model to switch · /crew <task>", "1;38;5;209", "38;5;245"))
    lines.append(bot)

    print("\n".join(lines))


def _print_help() -> None:
    print(
        "\nCommands:\n"
        "  <message>             Chat & code directly with the Coder agent\n"
        "  /model [role|id]      Open arrow-key model selector (or /model coder|reviewer|security|subagent|show)\n"
        "  /crew <task>          Run full Coder -> Test Gate -> Reviewer + Security/Bugs loop\n"
        "  /review [note]        Run read-only Reviewer + Security/Bugs audit on current git diff\n"
        "  /diff                 Show current git diff in this workspace\n"
        "  /test [cmd]           Show, set, or run the deterministic test gate command\n"
        "  /tools                List active tools\n"
        "  /clear                Reset conversation history\n"
        "  exit / Ctrl-D         Quit bradley-code"
    )


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    cwd = args.dir.expanduser().resolve()
    if not cwd.is_dir():
        print(f"Error: directory not found: {cwd}", file=sys.stderr)
        return 1

    _load_env_files(cwd)
    saved_cfg = _load_user_config()

    base_model = _resolve_model(args.model, saved_default=saved_cfg.get("coder_model"))
    coder_model = args.coder_model or base_model
    reviewer_model = args.reviewer_model or (args.model and base_model) or saved_cfg.get("reviewer_model") or coder_model
    security_model = args.security_model or (args.model and base_model) or saved_cfg.get("security_model") or reviewer_model
    subagent_model = args.subagent_model or (args.model and base_model) or saved_cfg.get("subagent_model") or coder_model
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
    input_history: list[str] = []

    while True:
        try:
            user_input = read_repl_line("bradley-code> ", input_history).strip()
        except EOFError:
            print()
            return 0
        except KeyboardInterrupt:
            print("\n(Use 'exit' or Ctrl-D to quit)")
            continue

        if not user_input:
            continue
        if not input_history or input_history[-1] != user_input:
            input_history.append(user_input)
        if user_input.lower() in {"exit", "quit"}:
            return 0
        # Accept either `/` or `\` prefix for slash commands (e.g. /model or \model)
        cmd_input = "/" + user_input[1:] if user_input.startswith("\\") else user_input
        if cmd_input in {"/", "/help"}:
            _print_help()
            continue
        if cmd_input == "/clear":
            harness.reset()
            print("Conversation cleared.")
            continue
        if cmd_input == "/tools":
            for tool in tools.list_tools():
                tag = " [confirm]" if tool.requires_confirmation else ""
                print(f"  - {tool.name}{tag}: {tool.description}")
            continue
        if cmd_input == "/diff":
            print(_colorize_diff(capture_changes(cwd)))
            continue
        if cmd_input.startswith("/test"):
            parts = cmd_input.split(maxsplit=1)
            if len(parts) == 2 and parts[1].strip():
                session_state["test_cmd"] = parts[1].strip()
                print(f"Test gate set to: {session_state['test_cmd']}")
            if session_state["test_cmd"]:
                _, report = run_test_gate(cwd, session_state["test_cmd"])
                print(report)
            else:
                print("No test command set. Usage: /test pytest")
            continue
        if cmd_input.startswith("/model"):
            tokens = cmd_input.split()
            arg1 = tokens[1] if len(tokens) >= 2 else ""
            arg2 = tokens[2] if len(tokens) >= 3 else ""

            if arg1.lower() in {"show", "status"}:
                print(
                    f"  Coder:    {coder_model}\n"
                    f"  Reviewer: {reviewer_model}\n"
                    f"  Security: {security_model}\n"
                    f"  Subagent: {subagent_model}"
                )
                continue

            role_target = "all"
            direct_model = ""
            if arg1.lower() in _ROLE_TARGETS:
                role_target = arg1.lower()
                direct_model = arg2
            elif arg1:
                direct_model = arg1

            role_current = {
                "all": coder_model,
                "coder": coder_model,
                "reviewer": reviewer_model,
                "security": security_model,
                "subagent": subagent_model,
            }[role_target]

            chosen = direct_model or select_model_interactive(
                role_current,
                role_label="all roles" if role_target == "all" else f"{role_target} role",
            )
            if not chosen:
                print("Model unchanged.")
                continue

            if role_target == "all":
                coder_model = reviewer_model = security_model = subagent_model = chosen
                harness.model = chosen
                _save_user_config(
                    {
                        "coder_model": chosen,
                        "reviewer_model": chosen,
                        "security_model": chosen,
                        "subagent_model": chosen,
                    }
                )
                print(_c(f"✓ Switched all roles to: {chosen}", "1;32"))
            elif role_target == "coder":
                coder_model = chosen
                harness.model = chosen
                _save_user_config({"coder_model": chosen})
                print(_c(f"✓ Switched Coder to: {chosen}", "1;32"))
            elif role_target == "reviewer":
                reviewer_model = chosen
                _save_user_config({"reviewer_model": chosen})
                print(_c(f"✓ Switched Reviewer to: {chosen}", "1;32"))
            elif role_target == "security":
                security_model = chosen
                _save_user_config({"security_model": chosen})
                print(_c(f"✓ Switched Security to: {chosen}", "1;32"))
            elif role_target == "subagent":
                subagent_model = chosen
                _save_user_config({"subagent_model": chosen})
                print(_c(f"✓ Switched Subagent to: {chosen}", "1;32"))
            continue
        if cmd_input.startswith("/review"):
            note = cmd_input[len("/review"):].strip()
            try:
                result = make_orchestrator().run_review_only(context=note)
                print_crew_summary(result)
            except KeyboardInterrupt:
                print("\n[interrupted]")
            except Exception as exc:
                print(f"\nError: {exc}", file=sys.stderr)
            continue
        if cmd_input.startswith("/crew"):
            task_text = cmd_input[len("/crew"):].strip()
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
