"""Check both disclosed skills at their actual subprocess boundary."""
import subprocess
import unittest
from unittest.mock import patch

from sleep_audit.skill_loader import SkillError, catalog, read_skill, run_script


PREPARE = "prepare-hypnogram"
RESOLVE = "resolve-stage-code"
WINDOW = {"record_id": "sleep-edf-demo", "start_s": 0, "end_s": 600}


class SkillRuntimeTests(unittest.TestCase):
    def test_catalog_and_instructions(self):
        items = catalog()
        self.assertEqual([PREPARE, RESOLVE], [item["name"] for item in items])
        self.assertTrue(all(set(item) == {"name", "description"} for item in items))
        for item in items:
            with self.subTest(item=item["name"]):
                self.assertIn("Нельзя", read_skill(item["name"]))

    def test_prepare_real_script(self):
        self.assertEqual(WINDOW, run_script(PREPARE, WINDOW))

    def test_invalid_window_is_rejected(self):
        with self.assertRaisesRegex(SkillError, "misaligned_window"):
            run_script(PREPARE, WINDOW | {"start_s": 1})
        with self.assertRaisesRegex(SkillError, "invalid_skill_input"):
            run_script(PREPARE, WINDOW | {"unit": "minutes"})

    def test_resolve_real_script_requires_one_scheme(self):
        self.assertEqual(
            {"scheme": "sleep_edf_rk", "code": "4"},
            run_script(RESOLVE, {"schemes": ["sleep_edf_rk"], "code": "4"}),
        )
        with self.assertRaisesRegex(SkillError, "ambiguous_scheme"):
            run_script(RESOLVE, {"schemes": ["sleep_edf_rk", "aasm_v3"], "code": "4"})

    def test_unknown_skill_stops_before_execution(self):
        with patch("sleep_audit.skill_loader.subprocess.run") as process:
            with self.assertRaisesRegex(SkillError, "unknown_skill"):
                run_script("../prepare-hypnogram", WINDOW)
        process.assert_not_called()

    def test_timeout_has_fixed_error(self):
        with patch(
            "sleep_audit.skill_loader.subprocess.run",
            side_effect=subprocess.TimeoutExpired("blocked", 5),
        ):
            with self.assertRaisesRegex(SkillError, "skill_timeout"):
                run_script(PREPARE, WINDOW)


if __name__ == "__main__":
    unittest.main()
