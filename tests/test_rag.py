"""Tests for corpus provenance, retrieval policy and the real vector backend."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import shutil
import sqlite3
import struct
import tempfile
import unittest
from unittest.mock import patch

from sleep_audit import rag
from sleep_audit.corpus import CORPUS_DIR, read_snapshot

FILES_QUERY = "Чем гипнограмма Sleep-EDF отличается от файла записи PSG?"
RHYTHM_QUERY = "Как называется альфа-ритм в выбранной версии AASM?"


class RankedFixture:
    """Supply measured candidate scores without requiring model installation."""

    def __init__(self):
        self.chunks, self.active_rules, _ = read_snapshot()
        self.rows = {chunk["chunk_id"]: row for row, chunk in enumerate(self.chunks)}

    def ranked(self, query):
        weights = (
            [("aasm-archive-rhythm", .94), ("aasm-v3-rhythm", .91),
             ("aasm-v3-stages", .76), ("physionet-stages", .72), ("physionet-files", .70)]
            if query == RHYTHM_QUERY else
            [("physionet-files", .94), ("physionet-stages", .85), ("aasm-v3-stages", .69),
             ("aasm-archive-rhythm", .55), ("aasm-v3-rhythm", .50)]
        )
        return [(self.rows[chunk_id], score) for chunk_id, score in weights]


class SnapshotTests(unittest.TestCase):
    def test_exact_sources_and_version_families(self):
        chunks, active_rules, fingerprint = read_snapshot()
        self.assertEqual(len(fingerprint), 64)
        self.assertEqual({chunk["source_id"] for chunk in chunks}, {"aasm", "physionet"})
        self.assertEqual(len({chunk["chunk_id"] for chunk in chunks}), 5)
        self.assertEqual(active_rules, {"aasm-adult-rhythm-term": "aasm-v3-rhythm"})
        stage = next(chunk for chunk in chunks if chunk["chunk_id"] == "aasm-v3-stages")
        self.assertIn("keyboard shortcut", stage["text"])

    def test_modified_snapshot_stops_before_indexing(self):
        with tempfile.TemporaryDirectory() as temp:
            copy = Path(temp) / "corpus"
            shutil.copytree(CORPUS_DIR, copy)
            file = copy / "physionet-v1.json"
            file.write_bytes(file.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "Контрольная сумма"):
                read_snapshot(copy)


class RetrievalPolicyTests(unittest.TestCase):
    def setUp(self):
        self.index = RankedFixture()

    def test_conflicting_versions_and_top_k(self):
        hits = rag.search(self.index, RHYTHM_QUERY, top_k=1)
        self.assertEqual([hit["chunk_id"] for hit in hits], ["aasm-archive-rhythm", "aasm-v3-rhythm"])
        self.assertEqual([hit["eligible"] for hit in hits], [False, True])
        self.assertIn("Архивная", hits[0]["reason"])
        self.assertEqual(len(rag.search(self.index, FILES_QUERY, top_k=1)), 1)
        self.assertEqual(len(rag.search(self.index, FILES_QUERY, top_k=2)), 2)

    def test_threshold_controls_eligibility(self):
        loose = rag.search(self.index, FILES_QUERY, min_similarity=.80)
        strict = rag.search(self.index, FILES_QUERY, min_similarity=.96)
        self.assertEqual([hit["chunk_id"] for hit in loose if hit["eligible"]],
                         ["physionet-files", "physionet-stages"])
        self.assertFalse(any(hit["eligible"] for hit in strict))
        self.assertEqual([hit["score"] for hit in loose], [hit["score"] for hit in strict])

    def test_invalid_queries_and_search_parameters(self):
        with self.assertRaises(ValueError):
            rag.search(self.index, "   ")
        with self.assertRaises(ValueError):
            rag.search(self.index, FILES_QUERY, top_k=True)
        with self.assertRaises(ValueError):
            rag.search(self.index, FILES_QUERY, min_similarity=float("nan"))

    def test_verified_excerpt_is_taken_from_matching_revision(self):
        hits = rag.search(self.index, RHYTHM_QUERY)
        results = rag.validate_citations(
            [{"chunk_id": "aasm-v3-rhythm", "quote": "posterior   dominant rhythm"}], hits
        )
        self.assertEqual(results, [
            {"chunk_id": "aasm-v3-rhythm", "quote": "posterior dominant rhythm"}
        ])

    def test_archive_fabrication_wrong_source_and_wrong_quote_fail(self):
        hits = rag.search(self.index, RHYTHM_QUERY, top_k=1)
        bad = [
            {"chunk_id": "aasm-archive-rhythm", "quote": "alpha rhythm"},
            {"chunk_id": "invalid-chunk", "quote": "posterior dominant rhythm"},
            {"chunk_id": "physionet-files", "quote": "hypnogram"},
            {"chunk_id": "aasm-v3-rhythm", "quote": "a pharmacological recommendation"},
        ]
        for item in bad:
            with self.subTest(chunk=item["chunk_id"]), self.assertRaises(ValueError):
                rag.validate_citations([item], hits)


class FixedVectorEncoder:
    """Supply finite embeddings so the real SQLite extension can be tested separately."""

    def __init__(self, _cache):
        pass

    def encode(self, texts, prefix):
        def vector(position):
            values = [0.0] * rag.DIMENSIONS
            values[position] = 1.0
            return struct.pack(f"<{rag.DIMENSIONS}f", *values)

        if prefix == "passage":
            return [vector(position) for position, _ in enumerate(texts)]
        return [vector(0 if text == FILES_QUERY else 2) for text in texts]


@unittest.skipUnless(importlib.util.find_spec("sqlite_vec"), "sqlite-vec is not installed")
class BackendTests(unittest.TestCase):
    def test_index_idempotency_search_and_revision_mismatch(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(rag, "_E5", FixedVectorEncoder):
            cache = Path(temp)
            cold = rag.build_index(cache_dir=cache)
            warm = rag.build_index(cache_dir=cache)
            self.assertEqual(cold.path, warm.path)
            self.assertEqual(cold.ranked(FILES_QUERY)[0], (0, 1.0))
            self.assertEqual(warm.ranked(RHYTHM_QUERY)[0], (2, 1.0))
            with sqlite3.connect(cold.path) as db:
                db.execute("UPDATE metadata SET value='obsolete' WHERE key='embedding_revision'")
            with self.assertRaisesRegex(rag.IndexError, "не соответствует"):
                rag.build_index(cache_dir=cache)
            rebuilt = rag.build_index(cache_dir=cache, force=True)
            self.assertEqual(len(rebuilt.ranked(RHYTHM_QUERY)), 5)


@unittest.skipUnless(os.getenv("PIMIIM_TEST_MODEL") == "1", "set PIMIIM_TEST_MODEL=1 for real E5")
class ModelIntegrationTests(unittest.TestCase):
    def test_russian_questions_against_english_corpus(self):
        index = rag.build_index()
        psg = rag.search(index, FILES_QUERY)
        rhythm = rag.search(index, RHYTHM_QUERY)
        by_id = {hit["chunk_id"]: hit for hit in rhythm}
        self.assertTrue(any(hit["chunk_id"] == "physionet-files" and hit["eligible"] for hit in psg))
        self.assertTrue(by_id["aasm-v3-rhythm"]["eligible"])
        self.assertFalse(by_id["aasm-archive-rhythm"]["eligible"])
        self.assertNotEqual(psg[0]["score"], rhythm[0]["score"])
        self.assertFalse(any(hit["eligible"] for hit in rag.search(index, FILES_QUERY, min_similarity=.99)))


if __name__ == "__main__":
    unittest.main()
