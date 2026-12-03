"""UI checks at the Streamlit entry point and the graph boundary."""

import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from sleep_audit.ui import SCENARIOS, bounds, public_question_caption, stage_graph

try:
    from streamlit.testing.v1 import AppTest
except ModuleNotFoundError as exc:
    if exc.name != "streamlit":
        raise
    AppTest = None


APP = str(Path(__file__).resolve().parents[1] / "app.py")


class RecordingHarness:
    def __init__(self):
        self.starts = []
        self.decisions = []

    def start(self, question, **options):
        self.starts.append((question, options))
        run = SimpleNamespace(
            run_id=f"ui-run-{len(self.starts)}", message_id=f"ui-message-{len(self.starts)}",
            step=4, status="awaiting_confirmation", stop_reason=None, topic="rk_stages",
            answer="Ожидает подтверждения", hits=[], trace=[], results=[], citations=[],
            pending={"name": "lookup_stage_code", "arguments": {"scheme": "sleep_edf_rk", "code": "4"}},
        )
        run.trace_jsonl = lambda: "".join(json.dumps(row) + "\n" for row in run.trace)
        return run

    def resume(self, run, approved):
        self.decisions.append((run.run_id, approved))
        run.pending = None
        run.step += 1
        run.status = "complete" if approved else "stopped"
        run.answer = "Стадия 4" if approved else "Вызов отклонён"
        run.stop_reason = None if approved else "declined"
        if approved:
            run.results = [{
                "tool": "lookup_stage_code", "status": "ok", "version": "test-version",
                "chunk_ids": ["physionet-stages"], "provenance": {},
                "value": {"scheme": "sleep_edf_rk", "code": "4", "name": "Стадия 4", "row_id": "test-4"},
            }]
        return run


class GraphTests(unittest.TestCase):
    def test_chat_captions_only_keep_controlled_text(self):
        _, example = SCENARIOS[0]
        self.assertEqual(public_question_caption(example, "files"), example)
        private_text = "У Ивана Петрова апноэ, а что значит код 4?"
        self.assertEqual(public_question_caption(private_text, "rk_stages"), "Запрос по стадиям Sleep-EDF")
        self.assertEqual(public_question_caption(private_text, None), "Пользовательский запрос")

    def test_graph_uses_half_open_intervals_and_audited_epoch_ids(self):
        record = {"epochs": [
            {"epoch_id": "sample-a", "start_s": 0, "duration_s": 30, "code": "W"},
            {"epoch_id": "sample-b", "start_s": 60, "duration_s": 30, "code": "R"},
        ]}
        chart = stage_graph(record, (60, 90), ("sample-b",))
        self.assertEqual(bounds(record), (0, 30, 60, 90))
        shading, path, markers = (layer["data"]["values"] for layer in chart["layer"])
        self.assertEqual(shading, [{"seconds": 60, "end_seconds": 90}])
        self.assertEqual([(point["seconds"], point["segment"]) for point in path],
                         [(0, 0), (30, 0), (60, 1), (90, 1)])
        self.assertFalse(markers[0]["audited"])
        self.assertEqual(markers[1]["epoch_id"], "sample-b")
        self.assertTrue(markers[1]["audited"])


@unittest.skipIf(AppTest is None, "Streamlit is unavailable")
class StreamlitTests(unittest.TestCase):
    def make_app(self):
        harness = RecordingHarness()
        patcher = patch("sleep_audit.harness.Harness", return_value=harness)
        patcher.start()
        self.addCleanup(patcher.stop)
        app = AppTest.from_file(APP, default_timeout=10).run()
        self.assertFalse(app.exception, app.exception)
        return app, harness

    def test_approval_is_tied_to_one_message_and_rerun_does_not_repeat_it(self):
        app, harness = self.make_app()
        app.slider(key="audit_top_k").set_value(2)
        app.slider(key="audit_minimum").set_value(.8)
        app.chat_input[0].set_value("Покажи строку для кода 4 в этой записи").run()
        self.assertFalse(app.exception, app.exception)
        self.assertEqual(len(harness.starts), 1)
        self.assertEqual(harness.starts[0][1]["top_k"], 2)
        self.assertEqual(harness.starts[0][1]["min_similarity"], .8)
        self.assertEqual(harness.decisions, [])
        self.assertTrue(app.chat_input[0].proto.disabled)
        app.run()
        self.assertEqual(len(harness.starts), 1)
        self.assertEqual(harness.decisions, [])
        app.button(key="approve_ui-run-1").click().run()
        self.assertFalse(app.exception, app.exception)
        self.assertEqual(harness.decisions, [("ui-run-1", True)])
        self.assertFalse(app.chat_input[0].proto.disabled)
        self.assertTrue(any("Стадия 4" in text.value for text in app.text))
        self.assertEqual(len(app.get("download_button")), 1)
        app.run()
        self.assertFalse(app.exception, app.exception)
        self.assertEqual(len(harness.starts), 1)
        self.assertEqual(harness.decisions, [("ui-run-1", True)])

    def test_decline_leaves_no_tool_result_or_raw_input_in_history(self):
        app, harness = self.make_app()
        personal_input = "У Ивана Петрова апноэ, покажи код 4, test.user@example.org"
        app.chat_input[0].set_value(personal_input).run()
        app.button(key="decline_ui-run-1").click().run()
        self.assertFalse(app.exception, app.exception)
        self.assertEqual(harness.decisions, [("ui-run-1", False)])
        entries = app.session_state["audit_messages"]
        self.assertEqual(entries[0].caption, "Запрос по стадиям Sleep-EDF")
        self.assertFalse(any("Ивана Петрова" in text.value for text in app.text))
        self.assertFalse(any("test.user@example.org" in text.value for text in app.text))
        self.assertEqual(entries[0].run.results, [])
        self.assertEqual(entries[0].run.status, "stopped")


if __name__ == "__main__":
    unittest.main()
