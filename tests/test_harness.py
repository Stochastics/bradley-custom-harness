from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bradley_custom_harness.cli import main
from bradley_custom_harness.harness import Harness


def _make_sync_response(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
    )


def _make_stream_response(chunks: list[str]) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=c))])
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

    @patch("bradley_custom_harness.harness.litellm.completion")
    def test_error_rolls_back_user_message(self, mock_completion) -> None:
        mock_completion.side_effect = RuntimeError("network down")
        harness = Harness(model="openai/gpt-4o", system_prompt="sys")

        with self.assertRaises(RuntimeError):
            harness.send("Hi", stream=False)

        self.assertEqual(harness.messages, [{"role": "system", "content": "sys"}])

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
