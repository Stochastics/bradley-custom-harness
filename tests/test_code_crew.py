import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bradley_custom_harness.code_cli import (
    MODEL_PRESETS,
    ThinkingSpinner,
    _clip,
    _filter_slash_commands,
    _load_user_config,
    _save_user_config,
    main as code_main,
    select_model_interactive,
)
from bradley_custom_harness.code_crew import (
    APPROVED_MARKER,
    CodeCrewConfig,
    CodeCrewOrchestrator,
    capture_changes,
    create_subagent_tool,
    run_test_gate,
)
from bradley_custom_harness.harness import Harness
from bradley_custom_harness.tools import ToolRegistry, create_default_tools, preview_tool_diff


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

    def test_user_config_save_and_load_roundtrip(self) -> None:
        with TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "cfg.json"
            self.assertEqual(_load_user_config(cfg), {})
            _save_user_config({"coder_model": "openrouter/google/gemini-2.5-flash"}, cfg)
            _save_user_config({"security_model": "openrouter/deepseek/deepseek-v3.2"}, cfg)
            loaded = _load_user_config(cfg)
            self.assertEqual(loaded["coder_model"], "openrouter/google/gemini-2.5-flash")
            self.assertEqual(loaded["security_model"], "openrouter/deepseek/deepseek-v3.2")

    def test_slash_command_early_preview_filtering(self) -> None:
        all_cmds = _filter_slash_commands("/")
        self.assertGreaterEqual(len(all_cmds), 6)
        self.assertEqual(all_cmds[0][0], "/model")

        # Backslash also triggers early preview
        bs_cmds = _filter_slash_commands("\\m")
        self.assertEqual([c[0] for c in bs_cmds], ["/model"])

        # Space hides dropdown so arguments can be typed freely
        self.assertEqual(_filter_slash_commands("/crew build "), [])
        self.assertEqual(_filter_slash_commands("hello"), [])
        self.assertEqual(_clip("abcdef", 4), "abc…")

    def test_select_model_interactive_fallback_number_and_custom(self) -> None:
        import io

        buf = io.StringIO()
        with patch("builtins.input", return_value="2"):
            picked = select_model_interactive(MODEL_PRESETS[0][0], stream=buf)
        self.assertEqual(picked, MODEL_PRESETS[1][0])

        custom_idx = str(len(MODEL_PRESETS) + 1)
        with patch("builtins.input", side_effect=[custom_idx, "openrouter/qwen/qwen3-coder"]):
            picked_custom = select_model_interactive(MODEL_PRESETS[0][0], stream=buf)
        self.assertEqual(picked_custom, "openrouter/qwen/qwen3-coder")

        with patch("builtins.input", return_value=""):
            cancelled = select_model_interactive(MODEL_PRESETS[0][0], stream=buf)
        self.assertIsNone(cancelled)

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
    def test_spawn_subagent_runs_isolated_readonly_child(self, mock_completion) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "secret.py").write_text("TOKEN = 'abc'\n", encoding="utf-8")

            observed_child_tools: list[list[str]] = []

            def fake_completion(**kwargs):
                tool_names = [t["function"]["name"] for t in kwargs.get("tools", [])]
                if "spawn_subagent" not in tool_names:
                    observed_child_tools.append(tool_names)
                return next(responses)

            responses = iter(
                [
                    # Parent asks subagent to research secret.py
                    _make_sync_response(
                        "",
                        tool_calls=[
                            _tool_call(
                                "p1",
                                "spawn_subagent",
                                {"role": "researcher", "task": "Inspect secret.py"},
                            )
                        ],
                    ),
                    # Child calls read_file
                    _make_sync_response(
                        "",
                        tool_calls=[_tool_call("ch1", "read_file", {"path": "secret.py"})],
                    ),
                    # Child returns concise summary
                    _make_sync_response("secret.py defines TOKEN on line 1."),
                    # Parent answers user using subagent summary
                    _make_sync_response("Found it: TOKEN is in secret.py:1."),
                ]
            )
            mock_completion.side_effect = fake_completion

            base = create_default_tools(cwd=root, strict_workspace=True)
            parent_tools = ToolRegistry(
                [*base.list_tools(), create_subagent_tool(root, lambda: "openai/gpt-4o")]
            )
            parent = Harness(model="openai/gpt-4o", system_prompt="", tools=parent_tools)

            reply = parent.send("Where is TOKEN?", stream=False)

            self.assertIn("secret.py:1", reply)
            self.assertTrue(observed_child_tools)
            child_tool_set = set(observed_child_tools[0])
            self.assertEqual(child_tool_set, {"list_files", "glob_files", "grep_files", "read_file"})
            self.assertNotIn("spawn_subagent", child_tool_set)
            self.assertNotIn("write_file", child_tool_set)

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
