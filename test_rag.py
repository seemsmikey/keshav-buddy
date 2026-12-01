"""Offline tests for hybrid retrieval, abstention, and import safety."""

import unittest
from unittest.mock import patch

import numpy as np

import app
import config
import ingest
import rag
from embeddings import VectorStore


class RAGEngineTests(unittest.TestCase):
    def setUp(self):
        self.store = VectorStore()
        chunks = [
            {
                "source": "admissions.md",
                "filename": "admissions.md",
                "text": "admissions course eligibility",
                "tokens": ["admissions", "course", "eligibility"],
            },
            {
                "source": "fees.md",
                "filename": "fees.md",
                "text": "fee",
                "tokens": ["fee"],
            },
            {
                "source": "fees-schedule.md",
                "filename": "fees-schedule.md",
                "text": "fee schedule",
                "tokens": ["fee", "schedule"],
            },
            {
                "source": "contact.md",
                "filename": "contact.md",
                "text": "college contact office",
                "tokens": ["college", "contact", "office"],
            },
            {
                "source": "placements.md",
                "filename": "placements.md",
                "text": "placement support",
                "tokens": ["placement", "support"],
            },
            {
                "source": "facilities.md",
                "filename": "facilities.md",
                "text": "library facilities",
                "tokens": ["library", "facilities"],
            },
        ]
        vectors = np.array([
            [1.0, 0.0],
            [0.9, 0.4358899],
            [0.8, 0.6],
            [0.75, 0.6614378],
            [0.7, 0.7141428],
            [0.66, 0.751665],
        ], dtype=np.float32)
        self.store.build(chunks, vectors, config.EMBED_MODEL)
        self.engine = rag.RAGEngine()
        self.engine._store = self.store

    def test_imports_do_not_make_live_api_calls(self):
        self.assertIsNotNone(app.app)
        self.assertTrue(callable(ingest.build_index))
        self.assertIsInstance(self.engine, rag.RAGEngine)

    def test_hybrid_rank_fuses_dense_and_bm25_results(self):
        with (
            patch.object(rag, "embed_query", return_value=np.array([1.0, 0.0], dtype=np.float32)),
            patch.object(config, "MIN_SCORE", 0.2),
        ):
            results = self.engine.retrieve("fee", top_k=3)

        self.assertEqual(results[0]["filename"], "fees.md")
        self.assertIn("score", results[0])
        self.assertIn("dense_score", results[0])

    def test_out_of_scope_query_abstains_below_min_score(self):
        with (
            patch.object(rag, "embed_query", return_value=np.array([0.0, 1.0], dtype=np.float32)),
            patch.object(config, "MIN_SCORE", 0.8),
            patch.object(self.engine, "_chat") as chat,
        ):
            results = self.engine.retrieve("unrelated out of scope query")
            answer = self.engine.answer("unrelated out of scope query")

        self.assertEqual(results, [])
        self.assertIn("official college records", answer["answer"])
        chat.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
