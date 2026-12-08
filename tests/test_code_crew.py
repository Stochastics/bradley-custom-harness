import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bradley_custom_harness.code_cli import ThinkingSpinner, main as code_main
from bradley_custom_harness.code_crew import (
    APPROVED_MARKER,
    CodeCrewConfig,
    CodeCrewOrchestrator,
    capture_changes,
    run_test_gate,
)
from bradley_custom_harness.tools import create_default_tools, preview_tool_diff


def _make_sync_response(text: str, tool_calls=None) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=text, tool_calls=tool_calls)
            )
        ]
    )


def _tool_call(call_id: str, name: str, args: dict) -> SimpleNamespace:
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )


def _init_git_repo(root: Path) -> None:
    subprocess.run(["git", "init"], cwd=root, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=root, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=root, check=True, capture_output=True)


class TestWorkspaceTools(unittest.TestCase):
    def test_glob_grep_and_strict_sandbox(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src").mkdir()
            (root / "src" / "auth.py").write_text("def login(user):\n    return True\n", encoding="utf-8")
            (root / "README.md").write_text("# Demo\n", encoding="utf-8")

            tools = create_default_tools(cwd=root, strict_workspace=True)

            glob_out = tools.execute("glob_files", {"pattern": "*.py"})
            self.assertIn("src/auth.py", glob_out)
            self.assertNotIn("README.md", glob_out)

            grep_out = tools.execute("grep_files", {"pattern": "def login"})
            self.assertIn("src/auth.py:1: def login(user):", grep_out)

            escaped = tools.execute("read_file", {"path": "../outside.txt"})
            self.assertIn("escapes workspace root", escaped)

            diff = preview_tool_diff(
                root,
                "edit_file",
                {"path": "src/auth.py", "old_text": "return True", "new_text": "return bool(user)"},
                strict_workspace=True,
            )
            self.assertIn("-    return True", diff)
            self.assertIn("+    return bool(user)", diff)


class TestCodeCrew(unittest.TestCase):
    def test_capture_changes_includes_modified_and_untracked(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            (root / "app.py").write_text("x = 1\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=root, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=root, check=True, capture_output=True)

            (root / "app.py").write_text("x = 2\n", encoding="utf-8")
            (root / "new_helper.py").write_text("def helper(): return 42\n", encoding="utf-8")

            changes = capture_changes(root)
            self.assertIn("+x = 2", changes)
            self.assertIn("New file: new_helper.py", changes)
            self.assertIn("def helper(): return 42", changes)

    def test_run_test_gate_pass_and_fail(self) -> None:
        with TemporaryDirectory() as tmp:
            ok, out_ok = run_test_gate(Path(tmp), "python3 -c 'print(\"all good\")'")
            self.assertTrue(ok)
            self.assertIn("PASS", out_ok)

            bad, out_bad = run_test_gate(Path(tmp), "python3 -c 'import sys; sys.exit(1)'")
            self.assertFalse(bad)
            self.assertIn("FAIL", out_bad)

    @patch("bradley_custom_harness.harness.litellm.completion")
    def test_coder_security_rejection_and_fix_loop(self, mock_completion) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            (root / "calc.py").write_text("def run(expr):\n    return 0\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=root, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=root, check=True, capture_output=True)

            mock_completion.side_effect = [
                # Round 1 Coder writes unsafe eval
                _make_sync_response(
                    "",
                    tool_calls=[
                        _tool_call(
                            "c1",
                            "edit_file",
                            {"path": "calc.py", "old_text": "return 0", "new_text": "return eval(expr)"},
                        )
                    ],
                ),
                _make_sync_response("Implemented run()."),
                # Round 1 Reviewer approves
                _make_sync_response(f"Looks clean.\n{APPROVED_MARKER}"),
                # Round 1 Security rejects eval()
                _make_sync_response("1. HIGH: calc.py uses unsafe eval(expr). Replace with ast.literal_eval or int()."),
                # Round 1 Coder fixes it
                _make_sync_response(
                    "",
                    tool_calls=[
                        _tool_call(
                            "c2",
                            "edit_file",
                            {"path": "calc.py", "old_text": "return eval(expr)", "new_text": "return int(expr)"},
                        )
                    ],
                ),
                _make_sync_response("Replaced eval with int()."),
                # Round 2 Reviewer & Security both approve
                _make_sync_response(f"Solid.\n{APPROVED_MARKER}"),
                _make_sync_response(f"Safe now.\n{APPROVED_MARKER}"),
            ]

            config = CodeCrewConfig(
                coder_model="openai/gpt-4o",
                reviewer_model="openai/gpt-4o",
                security_model="openai/gpt-4o",
                test_cmd="python3 -c 'import calc; assert calc.run(\"42\") == 42'",
                max_review_rounds=2,
                stream=False,
                auto_approve=True,
            )
            result = CodeCrewOrchestrator(root, config).run_task("Implement run(expr)")

            self.assertTrue(result.tests_passed)
            self.assertTrue(result.reviewer_approved)
            self.assertTrue(result.security_approved)
            self.assertEqual(result.rounds_completed, 2)
            self.assertIn("return int(expr)", (root / "calc.py").read_text(encoding="utf-8"))

    def test_thinking_spinner_renders_and_clears_on_tty(self) -> None:
        import io
        import time

        class FakeTTY(io.StringIO):
            def isatty(self) -> bool:
                return True

        buf = FakeTTY()
        spinner = ThinkingSpinner(stream=buf)
        spinner.start("Security")
        time.sleep(0.25)
        spinner.stop()
        out = buf.getvalue()
        self.assertIn("[Security]", out)
        self.assertTrue(out.endswith("\r\033[2K"))

    @patch("bradley_custom_harness.harness.litellm.completion")
    def test_code_cli_review_flag(self, mock_completion) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            mock_completion.side_effect = [
                _make_sync_response(f"Clean.\n{APPROVED_MARKER}"),
                _make_sync_response(f"No security issues.\n{APPROVED_MARKER}"),
            ]
            exit_code = code_main(["--dir", str(root), "--review", "--no-stream", "-y"])
            self.assertEqual(exit_code, 0)


if __name__ == "__main__":
    unittest.main()
