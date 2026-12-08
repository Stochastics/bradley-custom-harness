from collections.abc import Callable
from dataclasses import dataclass
import difflib
import fnmatch
from pathlib import Path
import re
import subprocess
from typing import Any

IGNORED_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    "node_modules",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "dist",
    "build",
}
MAX_OUTPUT_CHARS = 12_000
MAX_GREP_FILE_BYTES = 1_000_000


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


def _resolve_path(base_dir: Path, raw_path: str, *, strict: bool = False) -> Path:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    resolved = path.resolve()
    if strict and not resolved.is_relative_to(base_dir):
        raise PermissionError(f"path '{raw_path}' escapes workspace root ({base_dir})")
    return resolved


def preview_tool_diff(
    cwd: str | Path,
    tool_name: str,
    tool_args: dict[str, Any],
    *,
    strict_workspace: bool = False,
    max_lines: int = 40,
) -> str:
    """Return a unified diff preview for write_file / edit_file before user confirmation."""
    base_dir = Path(cwd).resolve()
    raw_path = tool_args.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return ""
    try:
        target = _resolve_path(base_dir, raw_path, strict=strict_workspace)
    except PermissionError as exc:
        return f"[blocked] {exc}"

    if tool_name == "edit_file":
        old_text = str(tool_args.get("old_text") or "")
        new_text = str(tool_args.get("new_text") or "")
        if not target.exists():
            return f"(file not found: {raw_path})"
        original = target.read_text(encoding="utf-8", errors="replace")
        if original.count(old_text) != 1:
            return f"(old_text matches {original.count(old_text)} times in {raw_path})"
        updated = original.replace(old_text, new_text, 1)
    elif tool_name == "write_file":
        original = target.read_text(encoding="utf-8", errors="replace") if target.exists() else ""
        updated = str(tool_args.get("content") or "")
    else:
        return ""

    diff_lines = list(
        difflib.unified_diff(
            original.splitlines(),
            updated.splitlines(),
            fromfile=f"a/{raw_path}",
            tofile=f"b/{raw_path}",
            lineterm="",
            n=2,
        )
    )
    if not diff_lines:
        return "(no changes)"
    if len(diff_lines) > max_lines:
        extra = len(diff_lines) - max_lines
        diff_lines = [*diff_lines[:max_lines], f"... ({extra} more diff lines)"]
    return "\n".join(diff_lines)


def _iter_workspace_files(root: Path, base_dir: Path):
    """Yield files under root, pruning ignored directories."""
    if root.is_file():
        yield root
        return

    stack = [root]
    while stack:
        current = stack.pop()
        try:
            children = sorted(current.iterdir(), key=lambda p: p.name.lower(), reverse=True)
        except PermissionError:
            continue
        for child in children:
            if child.name in IGNORED_DIRS:
                continue
            if child.is_symlink():
                continue
            if child.is_dir():
                stack.append(child)
            elif child.is_file():
                yield child


def create_default_tools(
    cwd: str | Path | None = None,
    *,
    strict_workspace: bool = False,
) -> ToolRegistry:
    """Create the default coding toolset rooted at cwd."""
    base_dir = Path(cwd or Path.cwd()).resolve()

    def list_files(path: str = ".", max_depth: int = 3) -> str:
        target = _resolve_path(base_dir, path, strict=strict_workspace)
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

    def glob_files(pattern: str, path: str = ".") -> str:
        target = _resolve_path(base_dir, path, strict=strict_workspace)
        if not target.exists():
            return f"Error: path does not exist: {path}"
        matches: list[str] = []
        has_slash = "/" in pattern
        for file_path in _iter_workspace_files(target, base_dir):
            rel = file_path.relative_to(target).as_posix()
            candidate = rel if has_slash else file_path.name
            if fnmatch.fnmatch(candidate, pattern) or fnmatch.fnmatch(rel, pattern):
                display = file_path.relative_to(base_dir).as_posix() if file_path.is_relative_to(base_dir) else str(file_path)
                matches.append(display)
                if len(matches) >= 200:
                    matches.append("... (capped at 200 matches)")
                    break
        if not matches:
            return f"(no files matching '{pattern}')"
        return "\n".join(matches)

    def grep_files(pattern: str, path: str = ".", include: str = "*") -> str:
        target = _resolve_path(base_dir, path, strict=strict_workspace)
        if not target.exists():
            return f"Error: path does not exist: {path}"
        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error:
            regex = re.compile(re.escape(pattern), re.IGNORECASE)

        hits: list[str] = []
        for file_path in _iter_workspace_files(target, base_dir):
            if include != "*" and not fnmatch.fnmatch(file_path.name, include):
                continue
            try:
                if file_path.stat().st_size > MAX_GREP_FILE_BYTES:
                    continue
                raw = file_path.read_bytes()
                if b"\x00" in raw[:2048]:
                    continue
                text = raw.decode("utf-8", errors="replace")
            except OSError:
                continue

            display = file_path.relative_to(base_dir).as_posix() if file_path.is_relative_to(base_dir) else str(file_path)
            for lineno, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    snippet = line.strip()
                    if len(snippet) > 180:
                        snippet = snippet[:177] + "..."
                    hits.append(f"{display}:{lineno}: {snippet}")
                    if len(hits) >= 100:
                        hits.append("... (capped at 100 matches)")
                        return "\n".join(hits)
        if not hits:
            return f"(no matches for '{pattern}')"
        return "\n".join(hits)

    def read_file(path: str, start_line: int = 1, end_line: int = 500) -> str:
        target = _resolve_path(base_dir, path, strict=strict_workspace)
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
        target = _resolve_path(base_dir, path, strict=strict_workspace)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} chars to {path}"

    def edit_file(path: str, old_text: str, new_text: str) -> str:
        target = _resolve_path(base_dir, path, strict=strict_workspace)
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

    def run_command(command: str, timeout: int = 60) -> str:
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
                name="glob_files",
                description="Find files matching a glob pattern (e.g. '*.py', 'src/**/*.ts').",
                parameters={
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string", "description": "Glob pattern to match."},
                        "path": {"type": "string", "description": "Directory to search under (default '.')."},
                    },
                    "required": ["pattern"],
                },
                handler=glob_files,
                requires_confirmation=False,
            ),
            Tool(
                name="grep_files",
                description="Search text/regex across files in the workspace and return file:line matches.",
                parameters={
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string", "description": "Regex or text pattern to search for."},
                        "path": {"type": "string", "description": "File or directory to search under (default '.')."},
                        "include": {"type": "string", "description": "Optional filename glob filter (e.g. '*.py')."},
                    },
                    "required": ["pattern"],
                },
                handler=grep_files,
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
                        "timeout": {"type": "integer", "description": "Timeout in seconds (default 60)."},
                    },
                    "required": ["command"],
                },
                handler=run_command,
                requires_confirmation=True,
            ),
        ]
    )
