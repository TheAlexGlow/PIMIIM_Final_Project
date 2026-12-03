"""Check clinical coverage, provenance, source comparison and scoped retrieval."""

from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import Mock

from sleep_audit.corpus import CLINICAL_CORPUS_DIR, read_clinical_snapshot
from sleep_audit.harness import Harness

WINDOW = {"record_id": "sleep-edf-demo", "start_s": 0, "end_s": 600}
RAMELTEON = "Что пишут рекомендации о рамелтеоне при бессоннице?"


class RankedClinicalFixture:
    def __init__(self):
        self.chunks, self.active_rules, _ = read_clinical_snapshot()

    def ranked(self, query):
        # Give off-topic evidence higher scores to verify prefiltering before top-k.
        return [
            (index, .80 if chunk["topic"] == "insomnia_ramelteon" else .95)
            for index, chunk in enumerate(self.chunks)
        ]


class ClinicalCorpusTests(unittest.TestCase):
    def setUp(self):
        self.harness = Harness(clinical_index_factory=RankedClinicalFixture)

    def test_compare_three_guidelines_without_external_model(self):
        model = Mock()
        harness = Harness(clinical_index_factory=RankedClinicalFixture, model=model)
        run = harness.start(RAMELTEON, **WINDOW)
        self.assertEqual("complete", run.status)
        ids = {item["chunk_id"] for item in run.citations}
        self.assertEqual({"va-dod-ramelteon", "aasm-meds-ramelteon", "european-ramelteon"}, ids)
        self.assertIn("Данных недостаточно", run.answer)
        self.assertIn("Слабая за", run.answer)
        self.assertIn("не рекомендует рамелтеон", run.answer)
        model.choose.assert_not_called()

    def test_source_filter_and_controlled_followup(self):
        previous = self.harness.start(RAMELTEON, **WINDOW)
        run = self.harness.start("А что у VA/DoD?", history=[previous], **WINDOW)
        self.assertEqual(["va-dod-ramelteon"], [item["chunk_id"] for item in run.citations])

    def test_threshold_discards_weak_matches_and_top_k_reports_coverage(self):
        strict = self.harness.start(RAMELTEON, min_similarity=.95, **WINDOW)
        self.assertEqual("not_in_base", strict.stop_reason)
        self.assertFalse(strict.citations)
        limited = self.harness.start(RAMELTEON, top_k=1, **WINDOW)
        self.assertIn("Показано 1 из 3", limited.answer)

    def test_outage_uses_explicit_catalog_mode_with_no_fake_score(self):
        index = Mock(side_effect=RuntimeError)
        run = Harness(clinical_index_factory=index).start(
            "Какой препарат не принимать от бессонницы?", **WINDOW,
        )
        self.assertIn("дифенгидрамина и тразодона", run.answer)
        self.assertIn("Векторный поиск недоступен", run.answer)
        self.assertTrue(all(hit["score"] is None for hit in run.hits))
        self.assertIn('"mode": "catalog"', run.trace_jsonl())

    def test_personal_unsupported_and_unknown_queries_never_use_index(self):
        index = Mock(side_effect=AssertionError)
        harness = Harness(clinical_index_factory=index)
        questions = {
            "Какой препарат мне принимать от бессонницы?": "outside_scope",
            "Какие препараты от бессонницы при беременности?": "not_in_base",
            "Разрешён ли препарат флурбипрофен от бессонницы?": "not_in_base",
            "Рамелтеон при бессоннице, телефон +7 999 123-45-67": "outside_scope",
            "Тразодон от депрессии": "not_in_base",
            "Какие лекарства первой линии при пневмонии?": "outside_scope",
        }
        for question, reason in questions.items():
            with self.subTest(question=question):
                run = harness.start(question, **WINDOW)
                self.assertEqual(reason, run.stop_reason)
                self.assertFalse(run.citations)
                self.assertNotIn(question, run.trace_jsonl())
        index.assert_not_called()

    def test_sleep_onset_and_maintenance_are_distinct(self):
        onset = self.harness.start("Какие препараты рассматривают при бессоннице с трудностями засыпания?", **WINDOW)
        maintenance = self.harness.start("Какие препараты рассматривают при бессоннице с ночными пробуждениями?", **WINDOW)
        self.assertEqual(("insomnia_onset", "insomnia_maintenance"), (onset.topic, maintenance.topic))
        self.assertIn("aasm-meds-onset", {item["chunk_id"] for item in onset.citations})
        self.assertIn("aasm-meds-maintenance", {item["chunk_id"] for item in maintenance.citations})

    def test_catalog_integrity_and_scope(self):
        chunks, _, _ = read_clinical_snapshot()
        self.assertEqual({"va_dod_insomnia", "european_insomnia", "aasm_insomnia"}, {item["source_id"] for item in chunks})
        self.assertTrue(all(item["scope"] and item["strength"] for item in chunks))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "insomnia"
            shutil.copytree(CLINICAL_CORPUS_DIR, path)
            aasm = path / "aasm-2017.json"
            aasm.write_bytes(aasm.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "Контрольная сумма"):
                read_clinical_snapshot(path)


if __name__ == "__main__":
    unittest.main()
