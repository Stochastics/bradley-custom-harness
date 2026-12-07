import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bradley_custom_harness.crew import (
    SPEC_LOCKED_MARKER,
    CrewConfig,
    CrewOrchestrator,
    summarize_csv,
)
from bradley_custom_harness.crew_cli import main as crew_main


def _make_sync_response(text: str, tool_calls=None) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=text, tool_calls=tool_calls)
            )
        ]
    )


def _write_tool_call(call_id: str, path: str, content: str) -> SimpleNamespace:
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(
            name="write_file",
            arguments=json.dumps({"path": path, "content": content}),
        ),
    )


class TestCrew(unittest.TestCase):
    def test_summarize_csv_reports_types_and_missing(self) -> None:
        with TemporaryDirectory() as tmp:
            csv_file = Path(tmp, "sample.csv")
            csv_file.write_text(
                "name,score,mood\nalice,10,happy\nbob,20,\ncara,15,focused\n",
                encoding="utf-8",
            )
            summary = summarize_csv(csv_file)

        self.assertIn("**Rows:** 3", summary)
        self.assertIn("| score | numeric | 0 |", summary)
        self.assertIn("| mood | categorical (2 unique) | 1 |", summary)
        self.assertIn("| alice | 10 | happy |", summary)

    @patch("bradley_custom_harness.harness.litellm.completion")
    def test_orchestrator_early_lock_and_artifacts(self, mock_completion) -> None:
        with TemporaryDirectory() as tmp:
            csv_file = Path(tmp, "deploys.csv")
            csv_file.write_text(
                "sleep_hours,coffee_cups,broke_prod\n4.0,5,1\n8.0,1,0\n5.0,4,1\n7.5,2,0\n",
                encoding="utf-8",
            )
            out_dir = Path(tmp, "runs")

            # Round 1 PM -> Round 1 DS -> Round 2 PM (writes spec.md + SPEC_LOCKED)
            # -> Stage 2 DS (writes analysis.md + model.json)
            # -> Stage 3 Designer (writes index.html)
            mock_completion.side_effect = [
                _make_sync_response("Let's build a Deploy Risk Oracle! Can sleep & coffee predict broke_prod?"),
                _make_sync_response("Yes! Low sleep + high coffee strongly correlate with broke_prod."),
                _make_sync_response(
                    "",
                    tool_calls=[_write_tool_call("c1", "spec.md", "# Deploy Risk Oracle\nPredict broke_prod.")],
                ),
                _make_sync_response(f"Spec written.\n{SPEC_LOCKED_MARKER}"),
                _make_sync_response(
                    "",
                    tool_calls=[
                        _write_tool_call("c2", "analysis.md", "# Analysis\nAUC 0.90"),
                        _write_tool_call(
                            "c3",
                            "model.json",
                            json.dumps({"model_type": "logistic_regression", "intercept": 0.0, "weights": {"sleep_hours": -0.5}}),
                        ),
                    ],
                ),
                _make_sync_response("Saved analysis.md and model.json."),
                _make_sync_response(
                    "",
                    tool_calls=[_write_tool_call("c4", "index.html", "<html><body>Deploy Risk Oracle</body></html>")],
                ),
                _make_sync_response("Built index.html!"),
            ]

            config = CrewConfig(
                pm_model="openai/gpt-4o",
                ds_model="anthropic/claude-sonnet-4-5",
                designer_model="gemini/gemini-2.5-flash",
                max_rounds=3,
                stream=False,
                auto_approve=True,
            )
            result = CrewOrchestrator(config).run(csv_file, out_dir=out_dir)

            self.assertEqual(result.rounds_completed, 2)
            self.assertTrue(result.spec_locked)
            self.assertTrue(all(result.artifacts.values()), f"Missing artifacts: {result.artifacts}")

            trace_lines = (result.run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()
            events = [json.loads(line)["event"] for line in trace_lines]
            self.assertEqual(events[0], "run_start")
            self.assertEqual(events[-1], "run_end")
            self.assertIn("tool_call", events)

            transcript_text = (result.run_dir / "meeting_transcript.md").read_text(encoding="utf-8")
            self.assertIn("Deploy Risk Oracle", transcript_text)

    @patch("bradley_custom_harness.harness.litellm.completion")
    def test_orchestrator_wraps_up_when_max_rounds_hit(self, mock_completion) -> None:
        with TemporaryDirectory() as tmp:
            csv_file = Path(tmp, "mini.csv")
            csv_file.write_text("x,y\n1,0\n2,1\n", encoding="utf-8")
            out_dir = Path(tmp, "runs")

            mock_completion.side_effect = [
                _make_sync_response("Round 1 PM pitch."),
                _make_sync_response("Round 1 DS check."),
                # Wrap-up turn because max_rounds=1 never hit SPEC_LOCKED
                _make_sync_response("", tool_calls=[_write_tool_call("c1", "spec.md", "# Wrapped Spec")]),
                _make_sync_response(f"Locked!\n{SPEC_LOCKED_MARKER}"),
                # Modeling + retry nudge + Design + retry nudge
                _make_sync_response("Shall I proceed with modeling?"),
                _make_sync_response(
                    "",
                    tool_calls=[
                        _write_tool_call("c2", "analysis.md", "# Retried Analysis"),
                        _write_tool_call("c3", "model.json", "{}"),
                    ],
                ),
                _make_sync_response("Wrote modeling files."),
                _make_sync_response("Shall I build index.html?"),
                _make_sync_response("", tool_calls=[_write_tool_call("c4", "index.html", "<html></html>")]),
                _make_sync_response("Wrote index.html."),
            ]

            config = CrewConfig(
                pm_model="openai/gpt-4o",
                ds_model="openai/gpt-4o",
                designer_model="openai/gpt-4o",
                max_rounds=1,
                stream=False,
                auto_approve=True,
            )
            result = CrewOrchestrator(config).run(csv_file, out_dir=out_dir)

            self.assertEqual(result.rounds_completed, 1)
            self.assertTrue(result.spec_locked)
            self.assertTrue(result.artifacts["spec.md"])

    def test_crew_cli_missing_model_returns_2(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            code = crew_main(["examples/late_night_deploys.csv"])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
