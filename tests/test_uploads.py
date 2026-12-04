"""Regression coverage for bringing a file into the existing record analysis flow."""

from importlib.util import find_spec
from pathlib import Path
import os
import unittest
from unittest.mock import patch

from sleep_audit.harness import Harness
from sleep_audit.mcp_client import call_tool
from sleep_audit.records import RecordError, load_record
from sleep_audit.skill_loader import run_script
from sleep_audit.tool_contract import CONTINUITY, SUMMARY, TRANSITIONS
from sleep_audit.uploads import SNAPSHOT_ENV, parse_uploaded_record, record_snapshot_environment


CSV = b"start_s;duration_s;code\n60;30;R\n0;30;W\n30;30;N2\n"
JSON = b'{"epochs":[{"start_s":0,"duration_s":30,"code":"w"},{"start_s":30,"duration_s":30,"code":"4"}]}'


def no_index():
    raise RuntimeError("Index disabled for upload regression test")


class UploadTests(unittest.TestCase):
    def test_csv_and_json_are_normalized_to_existing_records(self):
        csv_record = parse_uploaded_record(b"\xef\xbb\xbf" + CSV, ".csv", "aasm_v3")
        json_record = parse_uploaded_record(JSON, ".json", "sleep_edf_rk")
        self.assertEqual(["W", "N2", "R"], [row["code"] for row in csv_record["epochs"]])
        self.assertEqual(["W", "4"], [row["code"] for row in json_record["epochs"]])
        self.assertEqual("s", csv_record["unit"])
        self.assertNotEqual(csv_record["record_id"], json_record["record_id"])

    def test_bad_rows_do_not_enter_the_record_catalog(self):
        cases = [
            (CSV, ".csv", "sleep_edf_rk", "код"),
            (b"start_s,duration_s,code\n0,30,W\n60,30,R", ".csv", "aasm_v3", "пропуски"),
            (b"start_s,duration_s,code\n0,30,W\n15,30,R", ".csv", "aasm_v3", "пересекаются"),
            (b"start_s,duration_s,code,patient\n0,30,W,private", ".csv", "aasm_v3", "Заголовок"),
            (b'{"epochs":[],"epochs":[]}', ".json", "aasm_v3", "повторяется"),
            (b'{"epochs":[{"start_s":false,"duration_s":30,"code":"W"}]}', ".json", "aasm_v3", "недопустимыми"),
        ]
        for data, extension, scheme, message in cases:
            with self.subTest(data=data), self.assertRaisesRegex(RecordError, message):
                parse_uploaded_record(data, extension, scheme)

    def test_only_the_requested_snapshot_is_visible_to_the_child(self):
        record = parse_uploaded_record(CSV, ".csv", "aasm_v3")
        other = parse_uploaded_record(JSON, ".json", "sleep_edf_rk")
        window = {"record_id": record["record_id"], "start_s": 0, "end_s": 90}

        with record_snapshot_environment(record) as env:
            snapshot = Path(env[SNAPSHOT_ENV])
            with patch.dict(os.environ, env):
                self.assertEqual(record, load_record(record["record_id"]))
                with self.assertRaises(RecordError):
                    load_record(other["record_id"])
        self.assertFalse(snapshot.exists())

        self.assertEqual(window, run_script("prepare-hypnogram", window, uploaded_record=record))
        with self.assertRaises(RecordError):
            load_record(record["record_id"])


@unittest.skipUnless(find_spec("mcp"), "Требуется установка SDK MCP.")
class UploadMCPTests(unittest.TestCase):
    def test_uploaded_record_is_used_by_the_chat_and_window_tools(self):
        record = parse_uploaded_record(CSV, ".csv", "aasm_v3")
        window = {"record_id": record["record_id"], "start_s": 0, "end_s": 90}
        run = Harness(index_factory=no_index).start(
            "Посчитай время сна и долю REM в этой записи", **window, uploaded_record=record,
        )
        self.assertEqual("complete", run.status, run.answer)
        result = run.results[0]
        self.assertEqual(SUMMARY, result["tool"])
        self.assertEqual(60, result["value"]["sleep_s"])
        self.assertEqual(30, result["value"]["rem_s"])
        self.assertEqual(.5, result["value"]["rem_fraction"])
        self.assertEqual(
            30, call_tool(CONTINUITY, window, uploaded_record=record)["value"]["sleep_latency_s"],
        )
        self.assertEqual(2, call_tool(TRANSITIONS, window, uploaded_record=record)["value"]["count"])
