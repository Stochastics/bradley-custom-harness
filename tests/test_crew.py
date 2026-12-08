import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bradley_custom_harness.crew import (
    REVIEW_APPROVED_MARKER,
    SPEC_LOCKED_MARKER,
    CrewConfig,
    CrewOrchestrator,
    inject_model_json,
    summarize_csv,
    summarize_model_schema,
    validate_ds_artifacts,
    validate_html_js,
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
                    tool_calls=[
                        _write_tool_call(
                            "c4",
                            "index.html",
                            "<html><body><script>const x = 1;</script></body></html>",
                        )
                    ],
                ),
                _make_sync_response("Built index.html!"),
                _make_sync_response(f"Looks clean and passes node --check.\n{REVIEW_APPROVED_MARKER}"),
            ]

            config = CrewConfig(
                pm_model="openai/gpt-4o",
                ds_model="anthropic/claude-sonnet-4-5",
                designer_model="gemini/gemini-2.5-flash",
                max_rounds=3,
                max_review_rounds=2,
                stream=False,
                auto_approve=True,
            )
            result = CrewOrchestrator(config).run(csv_file, out_dir=out_dir)

            self.assertEqual(result.rounds_completed, 2)
            self.assertTrue(result.spec_locked)
            self.assertTrue(result.review_approved)
            self.assertEqual(result.review_rounds_completed, 1)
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
                _make_sync_response(
                    "",
                    tool_calls=[
                        _write_tool_call(
                            "c4",
                            "index.html",
                            "<html><body><script>const ok = true;</script></body></html>",
                        )
                    ],
                ),
                _make_sync_response("Wrote index.html."),
                _make_sync_response(f"Clean.\n{REVIEW_APPROVED_MARKER}"),
            ]

            config = CrewConfig(
                pm_model="openai/gpt-4o",
                ds_model="openai/gpt-4o",
                designer_model="openai/gpt-4o",
                max_rounds=1,
                max_review_rounds=1,
                stream=False,
                auto_approve=True,
            )
            result = CrewOrchestrator(config).run(csv_file, out_dir=out_dir)

            self.assertEqual(result.rounds_completed, 1)
            self.assertTrue(result.spec_locked)
            self.assertTrue(result.artifacts["spec.md"])

    def test_validate_html_js_catches_syntax_error(self) -> None:
        with TemporaryDirectory() as tmp:
            bad = Path(tmp, "bad.html")
            bad.write_text("<html><body><script>const x = { a: 1 ;</script></body></html>", encoding="utf-8")
            ok_bad, report_bad = validate_html_js(bad)
            self.assertFalse(ok_bad)
            self.assertIn("syntax error", report_bad.lower())

            good = Path(tmp, "good.html")
            good.write_text("<html><body><script>const x = { a: 1 };</script></body></html>", encoding="utf-8")
            ok_good, report_good = validate_html_js(good)
            self.assertTrue(ok_good)
            self.assertIn("PASS", report_good)

            fetch_bad = Path(tmp, "fetch_bad.html")
            fetch_bad.write_text(
                "<html><body><script>fetch('data.csv').then(r => r.text());</script></body></html>",
                encoding="utf-8",
            )
            ok_fetch, report_fetch = validate_html_js(fetch_bad)
            self.assertFalse(ok_fetch)
            self.assertIn("file://", report_fetch)

            placeholder_bad = Path(tmp, "placeholder.html")
            placeholder_bad.write_text(
                "<html><body><script>window.MODEL_DATA = __MODEL_JSON__;</script></body></html>",
                encoding="utf-8",
            )
            ok_ph, report_ph = validate_html_js(placeholder_bad)
            self.assertFalse(ok_ph)
            self.assertIn("__MODEL_JSON__", report_ph)

    def test_inject_model_json_replaces_placeholder_and_escapes_script_tag(self) -> None:
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "model.json").write_text(
                json.dumps({"format": "anomaly", "note": "</script><script>alert(1)</script>"}),
                encoding="utf-8",
            )
            (run_dir / "index.html").write_text(
                "<html><body><script>document.addEventListener('DOMContentLoaded', () => { console.log(window.MODEL_DATA.format); });</script>"
                "<script>window.MODEL_DATA = __MODEL_JSON__;</script></body></html>",
                encoding="utf-8",
            )
            injected = inject_model_json(run_dir)
            self.assertTrue(injected)
            html = (run_dir / "index.html").read_text(encoding="utf-8")
            self.assertNotIn("__MODEL_JSON__", html)
            self.assertIn("<\\/script>", html)
            ok, report = validate_html_js(run_dir / "index.html")
            self.assertTrue(ok, report)

    def test_validate_ds_artifacts_checks_presence_and_valid_json(self) -> None:
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            self.assertEqual(len(validate_ds_artifacts(run_dir)), 2)

            (run_dir / "analysis.md").write_text("# Findings", encoding="utf-8")
            (run_dir / "model.json").write_text("{not valid json", encoding="utf-8")
            problems = validate_ds_artifacts(run_dir)
            self.assertEqual(len(problems), 1)
            self.assertIn("invalid JSON", problems[0])

            (run_dir / "model.json").write_text('{"format": "explorer"}', encoding="utf-8")
            self.assertEqual(validate_ds_artifacts(run_dir), [])

    @patch("bradley_custom_harness.harness.litellm.completion")
    def test_stage2_halts_when_ds_fails_to_write_artifacts(self, mock_completion) -> None:
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp, "stuck_run")
            run_dir.mkdir()
            (run_dir / "data.csv").write_text("x,y\n1,0\n", encoding="utf-8")
            (run_dir / "spec.md").write_text("# Spec", encoding="utf-8")

            # Initial Stage 2 turn + 2 retry nudges all fail to write files
            mock_completion.side_effect = [
                _make_sync_response("Checked packages."),
                _make_sync_response("Will run soon."),
                _make_sync_response("Still thinking."),
            ]
            config = CrewConfig(
                pm_model="openai/gpt-4o",
                ds_model="openai/gpt-4o",
                designer_model="openai/gpt-4o",
                stream=False,
                auto_approve=True,
            )
            with self.assertRaises(RuntimeError) as ctx:
                CrewOrchestrator(config).resume(run_dir)
            self.assertIn("Stage 2 failed", str(ctx.exception))
            self.assertFalse((run_dir / "index.html").exists())

    @patch("bradley_custom_harness.harness.litellm.completion")
    def test_reflection_loop_fixes_broken_js_and_approves(self, mock_completion) -> None:
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp, "existing_run")
            run_dir.mkdir()
            (run_dir / "spec.md").write_text("# Spec", encoding="utf-8")
            (run_dir / "analysis.md").write_text("# Analysis", encoding="utf-8")
            (run_dir / "model.json").write_text("{}", encoding="utf-8")

            mock_completion.side_effect = [
                # Designer initial broken JS
                _make_sync_response(
                    "",
                    tool_calls=[
                        _write_tool_call(
                            "d1",
                            "index.html",
                            "<html><body><script>const broken = { a: 1;</script></body></html>",
                        )
                    ],
                ),
                _make_sync_response("Initial HTML written."),
                # Reviewer Round 1 rejects (even if it tried to say APPROVED, js_ok=False blocks it!)
                _make_sync_response("1. Fix missing closing brace in script."),
                # Designer fixes JS
                _make_sync_response(
                    "",
                    tool_calls=[
                        _write_tool_call(
                            "d2",
                            "index.html",
                            "<html><body><script>const fixed = { a: 1 };</script></body></html>",
                        )
                    ],
                ),
                _make_sync_response("Fixed brace."),
                # Reviewer Round 2 approves
                _make_sync_response(f"All clear!\n{REVIEW_APPROVED_MARKER}"),
            ]

            config = CrewConfig(
                pm_model="openai/gpt-4o",
                ds_model="openai/gpt-4o",
                designer_model="openai/gpt-4o",
                reviewer_model="openai/gpt-4o",
                max_review_rounds=2,
                stream=False,
                auto_approve=True,
            )
            result = CrewOrchestrator(config).run_design_only(run_dir)

            self.assertTrue(result.review_approved)
            self.assertEqual(result.review_rounds_completed, 2)
            self.assertTrue(result.artifacts["review_notes.md"])

    @patch("bradley_custom_harness.harness.litellm.completion")
    def test_resume_runs_stage2_when_analysis_missing(self, mock_completion) -> None:
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp, "partial_run")
            run_dir.mkdir()
            (run_dir / "data.csv").write_text("x,y\n1,0\n2,1\n", encoding="utf-8")
            (run_dir / "spec.md").write_text("# Spec\nAnalyze x and y.", encoding="utf-8")

            mock_completion.side_effect = [
                # Stage 2 DS writes analysis.md + model.json
                _make_sync_response(
                    "",
                    tool_calls=[
                        _write_tool_call("s1", "analysis.md", "# Analysis"),
                        _write_tool_call("s2", "model.json", "{}"),
                    ],
                ),
                _make_sync_response("Done analysis."),
                # Stage 3 Designer writes index.html
                _make_sync_response(
                    "",
                    tool_calls=[
                        _write_tool_call(
                            "d1",
                            "index.html",
                            "<html><body><script>const ok = 1;</script></body></html>",
                        )
                    ],
                ),
                _make_sync_response("Built index.html."),
                # Stage 4 Reviewer approves
                _make_sync_response(f"LGTM.\n{REVIEW_APPROVED_MARKER}"),
            ]

            config = CrewConfig(
                pm_model="openai/gpt-4o",
                ds_model="openai/gpt-4o",
                designer_model="openai/gpt-4o",
                max_review_rounds=1,
                stream=False,
                auto_approve=True,
            )
            result = CrewOrchestrator(config).resume(run_dir)

            self.assertTrue(result.artifacts["analysis.md"])
            self.assertTrue(result.artifacts["model.json"])
            self.assertTrue(result.artifacts["index.html"])
            self.assertTrue(result.review_approved)

    def test_summarize_model_schema_compacts_large_lists(self) -> None:
        with TemporaryDirectory() as tmp:
            p = Path(tmp, "model.json")
            p.write_text(
                json.dumps({"format": "hybrid", "rows": [{"id": i, "state": "CA"} for i in range(100)]}),
                encoding="utf-8",
            )
            summary = summarize_model_schema(p)
            self.assertIn('"format": "hybrid"', summary)
            self.assertIn("+98 more items", summary)

    @patch("bradley_custom_harness.harness.litellm.completion")
    def test_run_review_only_fixes_existing_html(self, mock_completion) -> None:
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp, "review_run")
            run_dir.mkdir()
            (run_dir / "spec.md").write_text("# Spec", encoding="utf-8")
            (run_dir / "analysis.md").write_text("# Analysis", encoding="utf-8")
            (run_dir / "model.json").write_text('{"format": "explorer"}', encoding="utf-8")
            (run_dir / "index.html").write_text(
                "<html><body><script>const x = 1;</script></body></html>",
                encoding="utf-8",
            )

            mock_completion.side_effect = [
                _make_sync_response("1. Add missing .selected CSS."),
                _make_sync_response(
                    "",
                    tool_calls=[
                        _write_tool_call(
                            "f1",
                            "index.html",
                            "<html><head><style>.selected{color:blue}</style></head><body><script>const x = 1;</script></body></html>",
                        )
                    ],
                ),
                _make_sync_response("Fixed CSS."),
                _make_sync_response(f"All clean.\n{REVIEW_APPROVED_MARKER}"),
            ]

            config = CrewConfig(
                pm_model="openai/gpt-4o",
                ds_model="openai/gpt-4o",
                designer_model="openai/gpt-4o",
                reviewer_model="openai/gpt-4o",
                max_review_rounds=2,
                stream=False,
                auto_approve=True,
            )
            result = CrewOrchestrator(config).run_review_only(run_dir)
            self.assertTrue(result.review_approved)
            self.assertEqual(result.review_rounds_completed, 2)

    def test_crew_cli_missing_model_returns_2(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            code = crew_main(["examples/late_night_deploys.csv"])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
