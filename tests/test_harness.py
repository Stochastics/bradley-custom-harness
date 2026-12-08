from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bradley_custom_harness.cli import main
from bradley_custom_harness.harness import Harness
from bradley_custom_harness.tools import create_default_tools


def _make_sync_response(text: str, tool_calls=None) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=text, tool_calls=tool_calls)
            )
        ]
    )


def _make_stream_response(chunks: list[str]) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content=c, tool_calls=None))]
        )
        for c in chunks
    ]


class TestHarness(unittest.TestCase):
    @patch("bradley_custom_harness.harness.litellm.completion")
    def test_sync_turn_and_history(self, mock_completion) -> None:
        mock_completion.return_value = _make_sync_response("Hello there")
        harness = Harness(model="openai/gpt-4o", system_prompt="Be brief.")

        reply = harness.send("Hi", stream=False)

        self.assertEqual(reply, "Hello there")
        self.assertEqual(
            harness.messages,
            [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello there"},
            ],
        )

    @patch("bradley_custom_harness.harness.litellm.completion")
    def test_stream_turn_calls_delta(self, mock_completion) -> None:
        mock_completion.return_value = _make_stream_response(["Hel", "lo", "!"])
        harness = Harness(model="openai/gpt-4o", system_prompt="")
        seen: list[str] = []

        reply = harness.send("Hi", stream=True, on_delta=seen.append)

        self.assertEqual(reply, "Hello!")
        self.assertEqual(seen, ["Hel", "lo", "!"])
        self.assertEqual(len(harness.messages), 2)

    @patch("bradley_custom_harness.harness.time.sleep")
    @patch("bradley_custom_harness.harness.litellm.completion")
    def test_midstream_timeout_retries_with_non_streaming_fallback(self, mock_completion, mock_sleep) -> None:
        class MidStreamFallbackError(Exception):
            pass

        def failing_stream():
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="partial", tool_calls=None))])
            raise MidStreamFallbackError("The read operation timed out")

        mock_completion.side_effect = [
            failing_stream(),
            _make_sync_response("Recovered answer"),
        ]
        harness = Harness(model="openrouter/deepseek/deepseek-v3.2", system_prompt="", max_retries=2)
        seen: list[str] = []

        reply = harness.send("Hi", stream=True, on_delta=seen.append)

        self.assertEqual(reply, "Recovered answer")
        self.assertEqual(mock_completion.call_count, 2)
        self.assertTrue(mock_completion.call_args_list[0].kwargs["stream"])
        self.assertFalse(mock_completion.call_args_list[1].kwargs["stream"])
        self.assertEqual(mock_completion.call_args_list[0].kwargs["timeout"], 180.0)
        mock_sleep.assert_called_once()

    @patch("bradley_custom_harness.harness.time.sleep")
    @patch("bradley_custom_harness.harness.litellm.completion")
    def test_empty_stream_response_retries_sync(self, mock_completion, mock_sleep) -> None:
        mock_completion.side_effect = [
            _make_stream_response([""]),
            _make_sync_response("Non-empty fallback"),
        ]
        harness = Harness(model="openrouter/mistralai/mistral-large-4-0", system_prompt="", max_retries=2)

        reply = harness.send("Review this", stream=True)

        self.assertEqual(reply, "Non-empty fallback")
        self.assertEqual(mock_completion.call_count, 2)
        self.assertFalse(mock_completion.call_args_list[1].kwargs["stream"])
        mock_sleep.assert_called_once()

    @patch("bradley_custom_harness.harness.litellm.completion")
    def test_error_rolls_back_user_message(self, mock_completion) -> None:
        mock_completion.side_effect = RuntimeError("network down")
        harness = Harness(model="openai/gpt-4o", system_prompt="sys")

        with self.assertRaises(RuntimeError):
            harness.send("Hi", stream=False)

        self.assertEqual(harness.messages, [{"role": "system", "content": "sys"}])

    @patch("bradley_custom_harness.harness.litellm.completion")
    def test_sync_tool_call_loop(self, mock_completion) -> None:
        with TemporaryDirectory() as tmp:
            Path(tmp, "note.txt").write_text("hello world\n", encoding="utf-8")
            tools = create_default_tools(cwd=tmp)
            harness = Harness(model="openai/gpt-4o", system_prompt="", tools=tools)

            tool_call = SimpleNamespace(
                id="call_1",
                type="function",
                function=SimpleNamespace(name="read_file", arguments='{"path": "note.txt"}'),
            )
            mock_completion.side_effect = [
                _make_sync_response("", tool_calls=[tool_call]),
                _make_sync_response("The file says hello world."),
            ]

            reply = harness.send("Read note.txt", stream=False)

            self.assertEqual(reply, "The file says hello world.")
            self.assertEqual(mock_completion.call_count, 2)
            tool_msgs = [m for m in harness.messages if m["role"] == "tool"]
            self.assertEqual(len(tool_msgs), 1)
            self.assertIn("hello world", tool_msgs[0]["content"])

    @patch("bradley_custom_harness.harness.litellm.completion")
    def test_stream_tool_call_assembly_and_confirmation_denial(self, mock_completion) -> None:
        with TemporaryDirectory() as tmp:
            tools = create_default_tools(cwd=tmp)
            harness = Harness(model="openai/gpt-4o", system_prompt="", tools=tools)

            stream_step_1 = [
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(
                                content=None,
                                tool_calls=[
                                    SimpleNamespace(
                                        index=0,
                                        id="call_stream_1",
                                        function=SimpleNamespace(name="write_file", arguments='{"path": "a.txt", '),
                                    )
                                ],
                            )
                        )
                    ]
                ),
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(
                                content=None,
                                tool_calls=[
                                    SimpleNamespace(
                                        index=0,
                                        id=None,
                                        function=SimpleNamespace(name=None, arguments='"content": "hi"}'),
                                    )
                                ],
                            )
                        )
                    ]
                ),
            ]
            stream_step_2 = _make_stream_response(["Okay, ", "skipped."])
            mock_completion.side_effect = [stream_step_1, stream_step_2]

            reply = harness.send(
                "Create a.txt",
                stream=True,
                confirm_tool=lambda name, args: False,
            )

            self.assertEqual(reply, "Okay, skipped.")
            self.assertFalse(Path(tmp, "a.txt").exists())
            tool_msgs = [m for m in harness.messages if m["role"] == "tool"]
            self.assertEqual(tool_msgs[0]["content"], "Tool execution denied by user.")

    def test_default_tools_roundtrip(self) -> None:
        with TemporaryDirectory() as tmp:
            tools = create_default_tools(cwd=tmp)

            self.assertIn("Wrote", tools.execute("write_file", {"path": "demo.txt", "content": "alpha\nbeta\n"}))
            self.assertIn("demo.txt", tools.execute("list_files", {}))
            self.assertIn("1: alpha", tools.execute("read_file", {"path": "demo.txt"}))
            self.assertIn("Updated", tools.execute("edit_file", {"path": "demo.txt", "old_text": "beta", "new_text": "gamma"}))
            self.assertIn("2: gamma", tools.execute("read_file", {"path": "demo.txt"}))
            self.assertIn("exit_code: 0", tools.execute("run_command", {"command": "echo ok"}))

    def test_cli_missing_model_returns_2(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            code = main(["-p", "hello"])
        self.assertEqual(code, 2)

    @patch("bradley_custom_harness.harness.litellm.completion")
    def test_cli_one_shot_prompt(self, mock_completion) -> None:
        mock_completion.return_value = _make_sync_response("pong")
        code = main(["--model", "openai/gpt-4o", "--no-stream", "-p", "ping"])
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
