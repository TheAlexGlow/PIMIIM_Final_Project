import importlib.util
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sleep_audit import records
from sleep_audit.mcp_client import MCPError, _check_catalog, call_tool
from sleep_audit.tool_contract import LOOKUP, SUMMARY, validate_arguments, validate_result


DEMO = {"record_id": "sleep-edf-demo", "start_s": 0, "end_s": 600}
HAS_MCP = importlib.util.find_spec("mcp") is not None


class RecordTests(unittest.TestCase):
    def test_synthetic_reference(self):
        record = records.load_record(DEMO["record_id"])
        self.assertEqual(record["provenance"]["kind"], "synthetic")
        self.assertEqual(Counter(epoch["code"] for epoch in record["epochs"]),
                         {"W": 4, "1": 2, "2": 6, "3": 2, "4": 2, "R": 4})
        result = records.calculate_hypnogram_summary(**DEMO)
        validate_result(SUMMARY, result)
        value = result["value"]
        self.assertEqual(result["status"], "ok")
        self.assertEqual((value["window_s"], value["sleep_s"], value["rem_s"]), (600, 480, 120))
        self.assertEqual((value["denominator_s"], value["rem_fraction"]), (480, 0.25))
        self.assertEqual(value["epoch_ids"], [epoch["epoch_id"] for epoch in record["epochs"]])
        self.assertAlmostEqual(sum(row["fraction_of_sleep"] for row in value["stages"]
                                   if row["category"] == "sleep"), 1)

    def test_public_annotation_window(self):
        record = records.load_record("sleep-edf-open")
        actual = [(epoch["start_s"], epoch["duration_s"], epoch["code"]) for epoch in record["epochs"]]
        expected = list(zip(range(0, 600, 30), [30] * 20, ["W"] * 2 + ["1"] * 4 + ["2"] * 13 + ["3"]))
        self.assertEqual(record["provenance"]["license"].split()[0], "ODC-By")
        self.assertEqual(actual, expected)
        self.assertEqual(record["provenance"]["source_window_start_s"], 30570)

    def test_wake_only_and_end_exclusion(self):
        result = records.calculate_hypnogram_summary("sleep-edf-demo", 0, 120)
        value = result["value"]
        self.assertEqual((value["sleep_s"], value["denominator_s"], value["rem_s"]), (0, 0, 0))
        self.assertIsNone(value["rem_fraction"])
        self.assertIsNone(value["stages"][0]["fraction_of_sleep"])
        self.assertEqual(value["epoch_ids"], ["demo-001", "demo-002", "demo-003", "demo-004"])

    def test_quality_codes_and_gaps(self):
        record = records.load_record("sleep-edf-demo")
        record["epochs"] = [
            {"epoch_id": str(index), "start_s": start, "duration_s": 30, "code": code}
            for index, (start, code) in enumerate([(0, "W"), (30, "M"), (90, "?"), (120, "X"), (150, "R")])
        ]
        codes = records.load_stage_table()["sleep_edf_rk"]["codes"]
        value = records.summarize_window(record, 0, 180, codes)
        self.assertEqual(value["gaps_s"], 30)
        self.assertEqual(value["sleep_s"], 30)
        self.assertEqual(value["rem_fraction"], 1.0)
        self.assertEqual([row["category"] for row in value["quality"]], ["movement", "unscored", "unknown_code"])

    def test_validation_and_overlaps(self):
        for start, end, error in [
            (0, 0, "empty_window"), (120, 60, "empty_window"),
            (0, 630, "window_out_of_bounds"),
            (15, 60, "unaligned_window"), (0.0, 60, "invalid_window"),
        ]:
            with self.subTest(start=start, end=end):
                result = records.calculate_hypnogram_summary("sleep-edf-demo", start, end)
                self.assertEqual(result["value"]["error_code"], error)
                validate_result(SUMMARY, result)

        record = records.load_record("sleep-edf-demo")
        record["epochs"][1]["start_s"] = 20
        codes = records.load_stage_table()["sleep_edf_rk"]["codes"]
        with self.assertRaises(records.RecordError) as error:
            records.summarize_window(record, 0, 600, codes)
        self.assertEqual(error.exception.code, "overlapping_epochs")

    def test_lookup_and_read_error(self):
        rk = records.lookup_stage_code("sleep_edf_rk", "4")
        aasm = records.lookup_stage_code("aasm_v3", "4")
        for value in (rk, aasm):
            validate_result(LOOKUP, value)
        self.assertEqual(rk["value"]["row_id"], "rk-4")
        self.assertEqual(rk["value"]["citation"], "physionet-stages")
        self.assertEqual(aasm["status"], "not_found")
        self.assertIsNone(aasm["value"]["row_id"])
        self.assertEqual(aasm["value"]["citation"], "aasm-v3-stages")
        self.assertEqual(records.lookup_stage_code("unknown", "4")["value"]["error_code"], "ambiguous_scheme")
        with patch.object(records, "STAGE_TABLE", Path("missing-stage-codes.json")):
            self.assertEqual(records.lookup_stage_code("sleep_edf_rk", "4")["value"]["error_code"], "table_unreadable")

    def test_strict_argument_schema_and_wrong_catalog(self):
        for name, args in [
            (SUMMARY, {**DEMO, "unused": 1}),
            (SUMMARY, {**DEMO, "start_s": 0.0}),
            (SUMMARY, {**DEMO, "start_s": False}),
            (LOOKUP, {"scheme": "sleep_edf_rk", "code": "4\n"}),
            ("unapproved", {}),
        ]:
            with self.subTest(name=name, args=args), self.assertRaises(ValueError):
                validate_arguments(name, args)
        with self.assertRaises(MCPError):
            _check_catalog(SimpleNamespace(nextCursor=None, tools=[]))


@unittest.skipUnless(HAS_MCP, "Требуется установка официального SDK MCP.")
class MCPStdioTests(unittest.TestCase):
    def test_genuine_stdio_catalog_and_summary(self):
        result = call_tool(SUMMARY, DEMO)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["value"]["sleep_s"], 480)
        self.assertEqual(result["value"]["rem_fraction"], 0.25)

    def test_genuine_stdio_lookup_uses_exact_scheme(self):
        rk = call_tool(LOOKUP, {"scheme": "sleep_edf_rk", "code": "4"})
        aasm = call_tool(LOOKUP, {"scheme": "aasm_v3", "code": "4"})
        self.assertEqual(rk["value"]["row_id"], "rk-4")
        self.assertEqual(aasm["status"], "not_found")

    def test_genuine_stdio_domain_error_and_zero_sleep(self):
        result = call_tool(SUMMARY, {**DEMO, "end_s": 0})
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["value"]["error_code"], "empty_window")
        wake = call_tool(SUMMARY, {**DEMO, "end_s": 120})
        self.assertEqual(wake["value"]["sleep_s"], 0)
        self.assertIsNone(wake["value"]["rem_fraction"])


if __name__ == "__main__":
    unittest.main()
