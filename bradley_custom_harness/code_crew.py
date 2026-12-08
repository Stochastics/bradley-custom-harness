from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import subprocess
from typing import Any

from bradley_custom_harness.harness import Harness
from bradley_custom_harness.tools import Tool, ToolRegistry, create_default_tools

APPROVED_MARKER = "APPROVED"

CODER_SYSTEM_PROMPT = """\
You are a sharp, pragmatic Senior Software Engineer working directly inside the user's project directory.
You have workspace-sandboxed tools (`list_files`, `glob_files`, `grep_files`, `read_file`, `write_file`, `edit_file`, `run_command`, `spawn_subagent`).

Rules:
- Inspect before editing: use `glob_files`, `grep_files`, and `read_file` to understand existing conventions and code.
- Use `spawn_subagent` when you want a fresh, isolated read-only helper (`researcher`, `reviewer`, or `security`) to dig through many files or give an independent audit without cluttering your context. Do NOT spawn a subagent for a quick 1-file read.
- Keep edits surgical, clean, and well-scoped using `edit_file` when modifying existing files.
- Add or update unit tests when implementing behavior changes or bug fixes, and run tests via `run_command` to verify.
- Never fabricate tool outputs or skip fixing real errors. Keep final replies concise and concrete.
"""

RESEARCHER_SYSTEM_PROMPT = """\
You are a focused Codebase Researcher subagent running with strictly read-only tools (`list_files`, `glob_files`, `grep_files`, `read_file`).
Your job is to do the noisy searching and file reading so the parent Coder doesn't have to, then return a crisp, high-signal summary with exact file paths, line numbers, and symbol names.
Keep your final response concise and directly answer the delegated question.
"""

CODE_REVIEWER_SYSTEM_PROMPT = """\
You are a rigorous Staff Software Engineer acting as the Code Reviewer (read-only) for changes in this repository.
Your job is to inspect the git diff (and read surrounding files via read-only tools as needed) and catch real correctness, edge-case, or design bugs.

Check:
1. **Task Fit & Correctness**: Does the change actually solve the requested task cleanly without breaking existing behavior or public interfaces?
2. **Edge Cases & Error Handling**: Are empty inputs, None/null values, type mismatches, off-by-one errors, and failure paths handled cleanly?
3. **Code Quality & Tests**: Is the code readable, idiomatic, free of dead code, and backed by sensible tests?

Output format:
- If there are ANY real bugs, missing edge cases, broken logic, or untested risky changes, do NOT approve. Output a crisp numbered list of exact fixes (with file paths and symbols/lines) for the Coder.
- Only if the diff is genuinely solid and bug-free, write a 1–2 sentence sign-off ending with the exact token `APPROVED` on its own line.
"""

SECURITY_SYSTEM_PROMPT = """\
You are a pragmatic Application Security & Bug Hunter (read-only) auditing changes in this repository.
Your job is to find real vulnerabilities and high-impact crash/reliability bugs—NOT bikeshed style.

Check:
1. **Security**: Command/SQL/shell/XSS injection, path traversal (`../`), unsafe deserialization (`eval`/`pickle`/`yaml.load`), broken auth/access checks, hardcoded secrets or credential leaks, SSRF/unvalidated URLs.
2. **Crash & Reliability Bugs**: Unhandled exceptions, resource leaks (unclosed files/handles), race conditions, infinite loops, division by zero, unbounded memory/disk growth, subtle state corruption.

Output format:
- If you find ANY real security vulnerability or high-impact bug, do NOT approve. Give a concise numbered list with severity (`HIGH`/`MEDIUM`), exact file path + symbol/line, why it's dangerous, and the concrete fix.
- If there are no real security issues or crash bugs, write a 1–2 sentence sign-off ending with the exact token `APPROVED` on its own line.
"""


@dataclass(frozen=True)
class CodeCrewConfig:
    coder_model: str
    reviewer_model: str | None = None
    security_model: str | None = None
    subagent_model: str | None = None
    test_cmd: str = ""
    max_review_rounds: int = 2
    max_steps_per_turn: int = 16
    stream: bool = True
    auto_approve: bool = False
    strict_workspace: bool = True


@dataclass
class CodeCrewResult:
    cwd: Path
    tests_passed: bool | None = None
    reviewer_approved: bool = False
    security_approved: bool = False
    rounds_completed: int = 0
    coder_summary: str = ""
    reviewer_notes: str = ""
    security_notes: str = ""
    diff: str = ""


def _subset_tools(base_tools: ToolRegistry, allowed_names: set[str]) -> ToolRegistry:
    return ToolRegistry(
        [tool for tool in base_tools.list_tools() if tool.name in allowed_names]
    )


_SUBAGENT_ROLES: dict[str, tuple[str, str]] = {
    "researcher": ("Researcher", RESEARCHER_SYSTEM_PROMPT),
    "reviewer": ("Reviewer", CODE_REVIEWER_SYSTEM_PROMPT),
    "security": ("Security", SECURITY_SYSTEM_PROMPT),
}


def create_subagent_tool(
    cwd: Path,
    model_getter: Callable[[], str],
    *,
    strict_workspace: bool = True,
    max_steps: int = 8,
    on_subagent_start: Callable[[str, str, str], None] | None = None,
    on_subagent_end: Callable[[str, str], None] | None = None,
    on_tool_call: Callable[[str, str, dict[str, Any]], None] | None = None,
    on_tool_result: Callable[[str, str, str], None] | None = None,
    on_wait_start: Callable[[str], None] | None = None,
    on_wait_end: Callable[[str], None] | None = None,
) -> Tool:
    """Create a read-only `spawn_subagent` tool that isolates noisy exploration in a fresh Harness."""
    root = cwd.expanduser().resolve()

    def spawn_subagent(role: str, task: str) -> str:
        role_key = (role or "researcher").strip().lower()
        role_label, sys_prompt = _SUBAGENT_ROLES.get(role_key, _SUBAGENT_ROLES["researcher"])
        model = model_getter()
        # Harness guardrail: child gets ONLY read-only tools and NO spawn_subagent (prevents recursion).
        base_tools = create_default_tools(cwd=root, strict_workspace=strict_workspace)
        ro_tools = _subset_tools(base_tools, {"list_files", "glob_files", "grep_files", "read_file"})

        child = Harness(
            model=model,
            system_prompt=sys_prompt,
            tools=ro_tools,
            max_steps=max_steps,
            max_tokens=4096,
        )
        display_role = f"Subagent:{role_label}"
        if on_subagent_start is not None:
            on_subagent_start(display_role, model, task)

        reply = child.send(
            task,
            stream=False,
            on_tool_call=(lambda n, a: on_tool_call(display_role, n, a)) if on_tool_call else None,
            on_tool_result=(lambda n, r: on_tool_result(display_role, n, r)) if on_tool_result else None,
            on_wait_start=(lambda: on_wait_start(role_label)) if on_wait_start else None,
            on_wait_end=(lambda: on_wait_end(role_label)) if on_wait_end else None,
        )
        if on_subagent_end is not None:
            on_subagent_end(display_role, reply)
        return f"[{display_role} summary]\n{reply}"

    return Tool(
        name="spawn_subagent",
        description=(
            "Spawn an isolated, read-only subagent with a fresh context window to explore many files, "
            "trace a subsystem, or run a focused code/security audit, returning only a concise summary. "
            "Skip for quick 1-file lookups."
        ),
        parameters={
            "type": "object",
            "properties": {
                "role": {
                    "type": "string",
                    "enum": ["researcher", "reviewer", "security"],
                    "description": "Subagent persona: researcher (explore codebase), reviewer (code audit), or security (vulns/bugs).",
                },
                "task": {
                    "type": "string",
                    "description": "Self-contained question or audit instructions for the subagent, including what to return.",
                },
            },
            "required": ["role", "task"],
        },
        handler=spawn_subagent,
        requires_confirmation=False,
    )


def _run_git(cwd: Path, args: list[str], timeout: int = 10) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, (proc.stdout or proc.stderr).strip()
    except Exception:
        return 1, ""


def get_git_info(cwd: Path) -> tuple[bool, str, int]:
    """Return (is_git_repo, branch_name, dirty_file_count)."""
    code, inside = _run_git(cwd, ["rev-parse", "--is-inside-work-tree"])
    if code != 0 or inside != "true":
        return False, "", 0
    _, branch = _run_git(cwd, ["rev-parse", "--abbrev-ref", "HEAD"])
    if not branch or branch == "HEAD":
        branch = "detached"
    _, status = _run_git(cwd, ["status", "--porcelain"])
    dirty = len([line for line in status.splitlines() if line.strip()])
    return True, branch, dirty


def snapshot_workspace(cwd: Path, max_entries: int = 80) -> str:
    """Create a deterministic snapshot of the target directory and git status."""
    is_git, branch, dirty = get_git_info(cwd)
    tools = create_default_tools(cwd=cwd, strict_workspace=True)
    listing = tools.execute("list_files", {"path": ".", "max_depth": 2})
    lines = listing.splitlines()
    if len(lines) > max_entries:
        listing = "\n".join([*lines[:max_entries], f"... (+{len(lines) - max_entries} more entries)"])

    parts = [f"Workspace: {cwd}"]
    if is_git:
        parts.append(f"Git branch: {branch} ({dirty} uncommitted change(s))")
    else:
        parts.append("Git: not a git repository")
    parts.append(f"\nTop-level files:\n{listing}")
    return "\n".join(parts)


def capture_changes(cwd: Path, max_chars: int = 14_000) -> str:
    """Capture current git diff + preview of untracked files for Reviewer and Security agents."""
    cwd = cwd.expanduser().resolve()
    is_git, _, _ = get_git_info(cwd)
    if not is_git:
        tools = create_default_tools(cwd=cwd, strict_workspace=True)
        listing = tools.execute("list_files", {"path": ".", "max_depth": 3})
        return f"(Not a git repository — inspect workspace files directly.)\nFiles:\n{listing}"

    _, status = _run_git(cwd, ["status", "--short"])
    # Check if HEAD exists yet (fresh git init repo has no HEAD commit)
    head_code, _ = _run_git(cwd, ["rev-parse", "--verify", "HEAD"])
    if head_code == 0:
        _, diff_text = _run_git(cwd, ["diff", "HEAD"])
    else:
        _, staged = _run_git(cwd, ["diff", "--cached"])
        _, unstaged = _run_git(cwd, ["diff"])
        diff_text = "\n".join(part for part in (staged, unstaged) if part)

    parts: list[str] = []
    if status:
        parts.append(f"### git status --short\n```\n{status}\n```")
    if diff_text:
        parts.append(f"### git diff\n```diff\n{diff_text}\n```")

    # Include compact previews of newly created untracked files
    _, untracked_raw = _run_git(cwd, ["ls-files", "--others", "--exclude-standard"])
    untracked_files = [f.strip() for f in untracked_raw.splitlines() if f.strip()]
    for rel in untracked_files[:8]:
        fpath = (cwd / rel).resolve()
        if not fpath.is_file() or not fpath.is_relative_to(cwd):
            continue
        try:
            raw = fpath.read_bytes()
            if b"\x00" in raw[:2048]:
                parts.append(f"### New file: {rel}\n(binary file, {len(raw)} bytes)")
                continue
            content = raw.decode("utf-8", errors="replace")
            if len(content) > 2500:
                content = content[:2500] + "\n... [truncated]"
            parts.append(f"### New file: {rel}\n```\n{content}\n```")
        except OSError:
            continue

    if not parts:
        return "(No uncommitted changes detected in git working tree.)"

    combined = "\n\n".join(parts)
    if len(combined) > max_chars:
        combined = combined[:max_chars] + f"\n... [diff truncated at {max_chars} chars — use read_file/grep_files for details]"
    return combined


def run_test_gate(cwd: Path, test_cmd: str, timeout: int = 120) -> tuple[bool, str]:
    """Deterministically execute the configured test command and return (passed, report)."""
    if not test_cmd.strip():
        return True, "(no test command configured)"
    try:
        proc = subprocess.run(
            test_cmd,
            shell=True,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return False, f"FAIL: test command timed out after {timeout}s: `{test_cmd}`"

    output = "\n".join(p for p in (proc.stdout.strip(), proc.stderr.strip()) if p)
    if len(output) > 6000:
        output = output[-6000:]
    passed = proc.returncode == 0
    status = "PASS" if passed else f"FAIL (exit_code={proc.returncode})"
    return passed, f"{status}: `{test_cmd}`\n{output}".strip()


class CodeCrewOrchestrator:
    """Multi-agent coding crew: Coder -> Deterministic Test Gate -> Reviewer + Security/Bugs -> Fix Loop."""

    def __init__(
        self,
        cwd: Path,
        config: CodeCrewConfig,
        *,
        on_stage: Callable[[str], None] | None = None,
        on_agent_start: Callable[[str, str], None] | None = None,
        on_delta: Callable[[str], None] | None = None,
        on_agent_end: Callable[[str, str], None] | None = None,
        on_tool_call: Callable[[str, str, dict[str, Any]], None] | None = None,
        on_tool_result: Callable[[str, str, str], None] | None = None,
        confirm_tool: Callable[[str, str, dict[str, Any]], bool] | None = None,
        on_wait_start: Callable[[str], None] | None = None,
        on_wait_end: Callable[[str], None] | None = None,
    ) -> None:
        self.cwd = cwd.expanduser().resolve()
        self.config = config
        self.on_stage = on_stage
        self.on_agent_start = on_agent_start
        self.on_delta = on_delta
        self.on_agent_end = on_agent_end
        self.on_tool_call = on_tool_call
        self.on_tool_result = on_tool_result
        self.confirm_tool = confirm_tool
        self.on_wait_start = on_wait_start
        self.on_wait_end = on_wait_end

    def _run_turn(self, role: str, harness: Harness, prompt: str) -> str:
        if self.on_agent_start is not None:
            self.on_agent_start(role, harness.model)

        confirm_cb: Callable[[str, dict[str, Any]], bool] | None = None
        if not self.config.auto_approve and self.confirm_tool is not None:
            confirm_cb = lambda name, args: self.confirm_tool(role, name, args)

        reply = harness.send(
            prompt,
            stream=self.config.stream,
            on_delta=self.on_delta if self.config.stream else None,
            on_tool_call=(lambda name, args: self.on_tool_call(role, name, args)) if self.on_tool_call else None,
            on_tool_result=(lambda name, res: self.on_tool_result(role, name, res)) if self.on_tool_result else None,
            confirm_tool=confirm_cb,
            on_wait_start=(lambda: self.on_wait_start(role)) if self.on_wait_start else None,
            on_wait_end=(lambda: self.on_wait_end(role)) if self.on_wait_end else None,
        )
        if self.on_agent_end is not None:
            self.on_agent_end(role, reply)
        return reply

    def _build_agents(self) -> tuple[Harness, Harness, Harness]:
        all_tools = create_default_tools(cwd=self.cwd, strict_workspace=self.config.strict_workspace)
        ro_tools = _subset_tools(all_tools, {"list_files", "glob_files", "grep_files", "read_file"})

        sub_model = self.config.subagent_model or self.config.coder_model
        coder_tools = ToolRegistry(
            [
                *all_tools.list_tools(),
                create_subagent_tool(
                    self.cwd,
                    lambda: sub_model,
                    strict_workspace=self.config.strict_workspace,
                    on_tool_call=self.on_tool_call,
                    on_tool_result=self.on_tool_result,
                    on_wait_start=self.on_wait_start,
                    on_wait_end=self.on_wait_end,
                ),
            ]
        )

        coder = Harness(
            model=self.config.coder_model,
            system_prompt=CODER_SYSTEM_PROMPT,
            tools=coder_tools,
            max_steps=self.config.max_steps_per_turn,
            max_tokens=12288,
        )
        reviewer = Harness(
            model=self.config.reviewer_model or self.config.coder_model,
            system_prompt=CODE_REVIEWER_SYSTEM_PROMPT,
            tools=ro_tools,
            max_steps=self.config.max_steps_per_turn,
            max_tokens=8192,
        )
        security = Harness(
            model=self.config.security_model or self.config.reviewer_model or self.config.coder_model,
            system_prompt=SECURITY_SYSTEM_PROMPT,
            tools=ro_tools,
            max_steps=self.config.max_steps_per_turn,
            max_tokens=8192,
        )
        return coder, reviewer, security

    def run_task(self, task: str) -> CodeCrewResult:
        """Run full coding pipeline: Coder -> Test Gate -> Reviewer + Security/Bugs -> Fix loop."""
        if not self.cwd.is_dir():
            raise FileNotFoundError(f"Workspace directory not found: {self.cwd}")

        coder, reviewer, security = self._build_agents()
        snapshot = snapshot_workspace(self.cwd)

        if self.on_stage is not None:
            self.on_stage("Stage 1: Implementation (Coder)")

        coder_prompt = (
            f"Workspace overview:\n{snapshot}\n\n"
            f"Task:\n{task}\n\n"
            f"Inspect the relevant files first, implement the change cleanly, and run tests if available. "
            f"Summarize the files you changed and what you verified."
        )
        coder_summary = self._run_turn("Coder", coder, coder_prompt)

        return self._run_audit_loop(
            task=task,
            coder=coder,
            reviewer=reviewer,
            security=security,
            coder_summary=coder_summary,
            allow_fixes=True,
        )

    def run_review_only(self, context: str = "") -> CodeCrewResult:
        """Run ONLY the Test Gate + Code Reviewer + Security/Bugs audit on current workspace changes."""
        if not self.cwd.is_dir():
            raise FileNotFoundError(f"Workspace directory not found: {self.cwd}")

        coder, reviewer, security = self._build_agents()
        return self._run_audit_loop(
            task=context or "Audit the current uncommitted changes in this workspace.",
            coder=coder,
            reviewer=reviewer,
            security=security,
            coder_summary="",
            allow_fixes=False,
        )

    def _run_audit_loop(
        self,
        *,
        task: str,
        coder: Harness,
        reviewer: Harness,
        security: Harness,
        coder_summary: str,
        allow_fixes: bool,
    ) -> CodeCrewResult:
        max_rounds = max(1, self.config.max_review_rounds) if allow_fixes else 1
        tests_passed: bool | None = None
        reviewer_approved = False
        security_approved = False
        reviewer_notes = ""
        security_notes = ""
        diff_text = ""
        rounds_done = 0

        for round_num in range(1, max_rounds + 1):
            rounds_done = round_num

            # 1. Deterministic test gate (if configured)
            test_report = "(no test command configured)"
            if self.config.test_cmd.strip():
                if self.on_stage is not None:
                    self.on_stage(f"Gate (Round {round_num}/{max_rounds}): Running `{self.config.test_cmd}`")
                tests_passed, test_report = run_test_gate(self.cwd, self.config.test_cmd)
                if not tests_passed and allow_fixes and round_num < max_rounds:
                    fix_prompt = (
                        f"The deterministic test gate FAILED in Round {round_num}:\n\n"
                        f"{test_report}\n\n"
                        f"Fix the failing tests/code right now and re-verify."
                    )
                    coder_summary = self._run_turn("Coder", coder, fix_prompt)
                    continue

            diff_text = capture_changes(self.cwd)

            # 2. Code Reviewer (read-only)
            if self.on_stage is not None:
                self.on_stage(f"Stage 2 (Round {round_num}/{max_rounds}): Code Review & Security Audit")

            audit_context = (
                f"Task / Context:\n{task}\n\n"
                f"Test gate result:\n{test_report}\n\n"
                f"Current workspace diff & new files:\n{diff_text}\n\n"
                f"Use `read_file` or `grep_files` if you need surrounding context."
            )

            reviewer_notes = self._run_turn(
                "Reviewer",
                reviewer,
                f"{audit_context}\n\nReview for correctness, edge cases, and code quality. "
                f"List exact fixes if anything is wrong, or end with `{APPROVED_MARKER}`.",
            )
            reviewer_approved = (tests_passed is not False) and (APPROVED_MARKER in reviewer_notes)

            # 3. Security & Bugs Auditor (read-only)
            security_notes = self._run_turn(
                "Security",
                security,
                f"{audit_context}\n\nAudit for security vulnerabilities and high-impact crash/reliability bugs. "
                f"List exact fixes if anything is found, or end with `{APPROVED_MARKER}`.",
            )
            security_approved = (tests_passed is not False) and (APPROVED_MARKER in security_notes)

            if reviewer_approved and security_approved:
                break

            if not allow_fixes:
                break

            feedback_parts: list[str] = []
            if tests_passed is False:
                feedback_parts.append(f"### Test Gate Failure\n{test_report}")
            if not reviewer_approved:
                feedback_parts.append(f"### Code Reviewer Feedback\n{reviewer_notes}")
            if not security_approved:
                feedback_parts.append(f"### Security & Bugs Audit Feedback\n{security_notes}")

            fix_prompt = (
                f"Round {round_num} review requested fixes before sign-off:\n\n"
                + "\n\n".join(feedback_parts)
                + "\n\nAddress every real issue cleanly using `edit_file`/`write_file`, and verify with tests."
            )
            coder_summary = self._run_turn("Coder", coder, fix_prompt)

            # If this was the final allowed round, run one last deterministic test check if configured
            if round_num == max_rounds and self.config.test_cmd.strip():
                tests_passed, _ = run_test_gate(self.cwd, self.config.test_cmd)

        return CodeCrewResult(
            cwd=self.cwd,
            tests_passed=tests_passed,
            reviewer_approved=reviewer_approved,
            security_approved=security_approved,
            rounds_completed=rounds_done,
            coder_summary=coder_summary,
            reviewer_notes=reviewer_notes,
            security_notes=security_notes,
            diff=capture_changes(self.cwd),
        )
