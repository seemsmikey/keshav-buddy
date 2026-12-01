"""Offline tests for hybrid retrieval, abstention, and import safety."""

import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

import app
import config
import embeddings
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

    def test_timetable_query_includes_all_chunks_from_top_timetable(self):
        chunks = [
            {
                "source": "science_timetable.pdf",
                "filename": "science_timetable.pdf",
                "source_file": "science_timetable.pdf",
                "page": 1,
                "text": "Monday timetable period one",
                "tokens": ["monday", "timetable", "period", "one"],
            },
            {
                "source": "science_timetable.pdf",
                "filename": "science_timetable.pdf",
                "source_file": "science_timetable.pdf",
                "page": 2,
                "text": "Faculty workload teacher names",
                "tokens": ["faculty", "workload", "teacher", "names"],
            },
        ]
        store = VectorStore()
        store.build(
            chunks,
            np.array([[1.0, 0.0], [0.8, 0.6]], dtype=np.float32),
            config.EMBED_MODEL,
        )
        self.engine._store = store

        with (
            patch.object(rag, "embed_query", return_value=np.array([1.0, 0.0], dtype=np.float32)),
            patch.object(config, "MIN_SCORE", 0.2),
        ):
            results = self.engine.retrieve("show the timetable", top_k=1)

        self.assertEqual([chunk["page"] for chunk in results], [1, 2])
        messages = self.engine._build_messages("show the timetable", results)
        self.assertIn("Faculty workload teacher names", messages[1]["content"])
        self.assertIn("Room Number", messages[0]["content"])

    def test_source_file_endpoint_blocks_traversal_and_serves_supported_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "college_docs"
            root.mkdir()
            (root / "notice.png").write_bytes(b"png-data")
            outside = Path(temporary) / "outside.png"
            outside.write_bytes(b"private")

            with patch.object(config, "COLLEGE_DOCS_DIR", root):
                client = app.app.test_client()
                served = client.get("/source-file/notice.png")
                missing = client.get("/source-file/../outside.png")
                preview = client.get("/source-preview/notice.png")
                served_status = served.status_code
                missing_status = missing.status_code
                preview_pages = preview.get_json()["pages"]
                served.close()
                missing.close()
                preview.close()

        self.assertEqual(served_status, 200)
        self.assertEqual(missing_status, 404)
        self.assertEqual(preview_pages, ["/source-file/notice.png"])

    def test_vector_store_persists_embed_provider_and_guards_dimension(self):
        with tempfile.TemporaryDirectory() as temporary:
            index_path = Path(temporary) / "index_local.npz"
            self.store.build(
                self.store.chunks,
                self.store.vectors,
                "BAAI/bge-small-en-v1.5",
                embed_provider="local",
            )
            self.store.save(index_path)
            loaded = VectorStore.load(index_path)

        self.assertEqual(loaded.embed_provider, "local")
        self.assertEqual(loaded.embed_model, "BAAI/bge-small-en-v1.5")
        self.assertEqual(loaded.dim, 2)
        with self.assertRaises(ValueError):
            loaded.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=2)

    def test_embed_query_dispatches_to_local_provider_and_normalizes(self):
        with (
            patch.object(config, "EMBED_PROVIDER", "local"),
            patch.object(config, "LOCAL_EMBED_MODEL", "BAAI/bge-small-en-v1.5"),
            patch.object(
                embeddings,
                "_embed_local_batch",
                return_value=[np.array([3.0, 4.0], dtype=np.float32)],
            ) as local_batch,
        ):
            vec = embeddings.embed_query("test fee query")

        local_batch.assert_called_once_with(
            ["test fee query"],
            "BAAI/bge-small-en-v1.5",
            "RETRIEVAL_QUERY",
        )
        np.testing.assert_allclose(vec, np.array([0.6, 0.8], dtype=np.float32), atol=1e-5)

    def test_health_endpoint_reports_embed_provider_and_stats(self):
        with (
            patch.object(app, "engine", self.engine),
            patch.object(config, "EMBED_PROVIDER", self.store.embed_provider),
            patch.object(config, "EMBED_MODEL", self.store.embed_model),
        ):
            client = app.app.test_client()
            resp = client.get("/api/health")
            data = resp.get_json()
            status = resp.status_code
            resp.close()

        self.assertEqual(status, 200)
        self.assertEqual(data["embed_provider"], self.store.embed_provider)
        self.assertEqual(data["embed_model"], self.store.embed_model)
        self.assertEqual(data["chunk_count"], 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
