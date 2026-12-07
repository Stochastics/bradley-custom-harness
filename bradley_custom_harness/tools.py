from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import subprocess
from typing import Any

IGNORED_DIRS = {".git", ".venv", "__pycache__", "node_modules", ".mypy_cache", ".pytest_cache"}
MAX_OUTPUT_CHARS = 12_000


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., str]
    requires_confirmation: bool = False

    def to_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Registry of callable tools exposed to the model."""

    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list_tools(self) -> list[Tool]:
        return list(self._tools.values())

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.to_schema() for tool in self._tools.values()]

    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        tool = self._tools.get(name)
        if tool is None:
            return f"Error: unknown tool '{name}'."
        try:
            result = tool.handler(**arguments)
        except TypeError as exc:
            return f"Error: invalid arguments for '{name}': {exc}"
        except Exception as exc:
            return f"Error running '{name}': {exc}"
        return _truncate(str(result))


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    return f"{text[:limit]}\n... [truncated {omitted} chars]"


def _resolve_path(base_dir: Path, raw_path: str) -> Path:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def create_default_tools(cwd: str | Path | None = None) -> ToolRegistry:
    """Create the default coding toolset rooted at cwd."""
    base_dir = Path(cwd or Path.cwd()).resolve()

    def list_files(path: str = ".", max_depth: int = 3) -> str:
        target = _resolve_path(base_dir, path)
        if not target.exists():
            return f"Error: path does not exist: {path}"
        if target.is_file():
            return str(target.relative_to(base_dir) if target.is_relative_to(base_dir) else target)

        entries: list[str] = []

        def _walk(current: Path, depth: int) -> None:
            if depth > max_depth or len(entries) >= 200:
                return
            try:
                children = sorted(current.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            except PermissionError:
                return
            for child in children:
                if child.name in IGNORED_DIRS:
                    continue
                rel = child.relative_to(target)
                suffix = "/" if child.is_dir() else ""
                entries.append(f"{rel}{suffix}")
                if child.is_dir():
                    _walk(child, depth + 1)

        _walk(target, 1)
        if not entries:
            return "(empty directory)"
        return "\n".join(entries)

    def read_file(path: str, start_line: int = 1, end_line: int = 500) -> str:
        target = _resolve_path(base_dir, path)
        if not target.exists():
            return f"Error: file not found: {path}"
        if target.is_dir():
            return f"Error: '{path}' is a directory. Use list_files instead."
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        start = max(1, start_line)
        end = min(total, max(start, end_line))
        if total == 0:
            return "(empty file)"
        numbered = [f"{i}: {lines[i - 1]}" for i in range(start, end + 1)]
        header = f"Showing lines {start}-{end} of {total} in {path}\n"
        return header + "\n".join(numbered)

    def write_file(path: str, content: str) -> str:
        target = _resolve_path(base_dir, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} chars to {path}"

    def edit_file(path: str, old_text: str, new_text: str) -> str:
        target = _resolve_path(base_dir, path)
        if not target.exists():
            return f"Error: file not found: {path}"
        content = target.read_text(encoding="utf-8")
        count = content.count(old_text)
        if count == 0:
            return f"Error: old_text not found in {path}."
        if count > 1:
            return f"Error: old_text matched {count} times in {path}; provide more context to make it unique."
        updated = content.replace(old_text, new_text, 1)
        target.write_text(updated, encoding="utf-8")
        return f"Updated {path}"

    def run_command(command: str, timeout: int = 30) -> str:
        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=base_dir,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return f"Error: command timed out after {timeout}s"

        parts = [f"exit_code: {proc.returncode}"]
        if proc.stdout:
            parts.append(f"stdout:\n{proc.stdout.rstrip()}")
        if proc.stderr:
            parts.append(f"stderr:\n{proc.stderr.rstrip()}")
        return "\n".join(parts)

    return ToolRegistry(
        [
            Tool(
                name="list_files",
                description="List files and directories under a path (skips .git, .venv, node_modules).",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Directory path relative to working directory (default '.').",
                        },
                        "max_depth": {
                            "type": "integer",
                            "description": "Maximum directory depth to traverse (default 3).",
                        },
                    },
                },
                handler=list_files,
                requires_confirmation=False,
            ),
            Tool(
                name="read_file",
                description="Read a text file with line numbers.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Path to the file."},
                        "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                        "end_line": {"type": "integer", "description": "1-based end line inclusive (default 500)."},
                    },
                    "required": ["path"],
                },
                handler=read_file,
                requires_confirmation=False,
            ),
            Tool(
                name="write_file",
                description="Create or overwrite a file with the given content.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Path to the file to write."},
                        "content": {"type": "string", "description": "Full text content to write."},
                    },
                    "required": ["path", "content"],
                },
                handler=write_file,
                requires_confirmation=True,
            ),
            Tool(
                name="edit_file",
                description="Replace an exact unique substring in an existing file.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Path to the file to edit."},
                        "old_text": {"type": "string", "description": "Exact text to find (must match once)."},
                        "new_text": {"type": "string", "description": "Replacement text."},
                    },
                    "required": ["path", "old_text", "new_text"],
                },
                handler=edit_file,
                requires_confirmation=True,
            ),
            Tool(
                name="run_command",
                description="Execute a shell command in the current working directory and return its output.",
                parameters={
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "Shell command to run."},
                        "timeout": {"type": "integer", "description": "Timeout in seconds (default 30)."},
                    },
                    "required": ["command"],
                },
                handler=run_command,
                requires_confirmation=True,
            ),
        ]
    )
