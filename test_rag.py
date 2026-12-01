"""Offline tests for hybrid retrieval, abstention, and import safety."""

import json
import tempfile
import unittest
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

    def test_bm25_filters_hinglish_stopwords_and_normalizes_clg(self):
        tokens = rag._bm25_tokens(
            rag.tokenize_text("clg me samoshe ki price kya hai please batao")
        )
        self.assertEqual(tokens, ["college", "samoshe", "price"])

        chunks = [
            {
                "source": "bms_sem3_timetable.pdf",
                "filename": "bms_sem3_timetable.pdf",
                "source_file": "bms_sem3_timetable.pdf",
                "page": 1,
                "text": "BMS Semester 3 Timetable ME (L) Corporate Finance Lecture Room 101",
                "tokens": ["bms", "sem", "3", "timetable", "me", "l", "corporate", "finance", "lecture", "room", "101"],
            },
            {
                "source": "college_contact.md",
                "filename": "college_contact.md",
                "source_file": "college_contact.md",
                "page": None,
                "text": "Keshav Mahavidyalaya college office contact details and timings",
                "tokens": ["keshav", "mahavidyalaya", "college", "office", "contact", "details", "timings"],
            },
        ]
        # Pad beyond large_corpus threshold (>20) to verify the BM25 gate does not pick ME (L).
        for idx in range(20):
            chunks.append({
                "source": f"notice_{idx}.md",
                "filename": f"notice_{idx}.md",
                "text": f"Official notice {idx} with enough words for retrieval threshold check",
                "tokens": ["official", "notice", str(idx), "enough", "words", "retrieval", "threshold", "check"],
            })

        vectors = np.zeros((len(chunks), 2), dtype=np.float32)
        vectors[:, 0] = 0.5
        vectors[0] = np.array([0.65, 0.7599342], dtype=np.float32)  # bms_sem3_timetable.pdf
        vectors[1] = np.array([0.60, 0.8], dtype=np.float32)        # college_contact.md

        store = VectorStore()
        store.build(chunks, vectors, config.EMBED_MODEL)
        self.engine._store = store

        with (
            patch.object(rag, "embed_query", return_value=np.array([1.0, 0.0], dtype=np.float32)),
            patch.object(config, "MIN_SCORE", 0.3),
        ):
            results = self.engine.retrieve("clg me samoshe ki price kya hai", top_k=3)

        filenames = [item["filename"] for item in results]
        self.assertEqual(filenames, ["college_contact.md"])
        self.assertNotIn("bms_sem3_timetable.pdf", filenames)

    def test_refusal_reply_clears_sources_and_preview_files(self):
        hindi_refusal = (
            "क्षमा करें, आधिकारिक कॉलेज रिकॉर्ड में समोसे की कीमत के बारे में कोई जानकारी उपलब्ध नहीं है।"
        )
        hinglish_refusal = (
            "Maaf kijiye, official college records mein samoshe ki price ke baare mein koi jaankari uplabdh nahi hai."
        )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "college_docs"
            root.mkdir()
            (root / "bms_sem3_timetable.pdf").write_bytes(b"%PDF-1.4\n")

            timetable_chunk = {
                "source": "bms_sem3_timetable.pdf",
                "filename": "bms_sem3_timetable.pdf",
                "source_file": "bms_sem3_timetable.pdf",
                "page": 1,
                "text": "BMS Sem 3 Timetable",
                "score": 0.72,
            }

            with (
                patch.object(config, "COLLEGE_DOCS_DIR", root),
                patch.object(config, "PROVIDER", "cloud"),
                patch.object(app, "engine", self.engine),
                patch.object(self.engine, "retrieve", return_value=[timetable_chunk]),
            ):
                client = app.app.test_client()
                with patch.object(self.engine, "_chat", return_value=(hindi_refusal, "groq")):
                    resp = client.post("/api/chat", json={"question": "clg me samoshe ki price kya hai"})
                    chat_data = resp.get_json()
                    resp.close()

                with patch.object(self.engine, "_chat", return_value=(hinglish_refusal, "groq")):
                    stream_events = list(self.engine.stream_answer("clg me samoshe ki price kya hai"))

        self.assertEqual(chat_data["answer"], hindi_refusal)
        self.assertEqual(chat_data["sources"], [])
        self.assertEqual(chat_data["preview_files"], [])
        sources_event = next(event for event in stream_events if event["type"] == "sources")
        self.assertEqual(sources_event["sources"], [])

    def test_non_refusal_reply_keeps_sources(self):
        real_answer = "College office timings are 9:00 AM to 5:30 PM on weekdays; Sunday service is not available."
        with (
            patch.object(config, "PROVIDER", "cloud"),
            patch.object(
                self.engine,
                "retrieve",
                return_value=[{"source": "contact.md", "filename": "contact.md", "text": "9 AM to 5:30 PM", "score": 0.9}],
            ),
            patch.object(self.engine, "_chat", return_value=(real_answer, "groq")),
        ):
            result = self.engine.answer("college office timings")

        self.assertEqual(result["answer"], real_answer)
        self.assertEqual(len(result["sources"]), 1)
        self.assertEqual(result["sources"][0]["filename"], "contact.md")

    def test_no_answer_prefix_instruction_stripping_and_stream_suppression(self):
        messages = self.engine._build_messages(
            "clg me samoshe ki price kya hai",
            [{"source": "contact.md", "filename": "contact.md", "text": "Office contact"}],
            use_rag=True,
        )
        self.assertIn("[NO_ANSWER]", messages[0]["content"])

        for phrase in (
            "[NO_ANSWER] Sorry, there is no information about samosa prices.",
            "[NO_ANSWER]: उपलब्ध संदर्भ में इस विषय पर कोई जानकारी नहीं है।",
            "उपलब्ध संदर्भ में समोसे की कीमत के बारे में कोई जानकारी नहीं है।",
            "This is not mentioned in the provided documents.",
            "I do not have information about canteen samosa prices.",
        ):
            self.assertTrue(rag.is_refusal(phrase), f"Expected refusal for: {phrase}")

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "college_docs"
            root.mkdir()
            (root / "bms_sem3_timetable.pdf").write_bytes(b"%PDF-1.4\n")
            (root / "bcom_sem1_sec_b_timetable.pdf").write_bytes(b"%PDF-1.4\n")

            timetable_chunk = {
                "source": "bms_sem3_timetable.pdf",
                "filename": "bms_sem3_timetable.pdf",
                "source_file": "bms_sem3_timetable.pdf",
                "page": 1,
                "text": "BMS Sem 3 Timetable",
                "score": 0.72,
            }
            bcom_chunk = {
                "source": "bcom_sem1_sec_b_timetable.pdf",
                "filename": "bcom_sem1_sec_b_timetable.pdf",
                "source_file": "bcom_sem1_sec_b_timetable.pdf",
                "page": 1,
                "text": "B.Com Hons Sem 1 Section B Timetable",
                "score": 0.91,
            }

            with (
                patch.object(config, "COLLEGE_DOCS_DIR", root),
                patch.object(config, "PROVIDER", "cloud"),
                patch.object(app, "engine", self.engine),
            ):
                client = app.app.test_client()
                with (
                    patch.object(self.engine, "retrieve", return_value=[timetable_chunk]),
                    patch.object(
                        self.engine,
                        "_chat",
                        return_value=("[NO_ANSWER] कोई जानकारी नहीं है।", "groq"),
                    ),
                ):
                    stream_resp = client.post(
                        "/api/chat/stream",
                        json={"question": "clg me samoshe ki price kya hai"},
                    )
                    raw_sse = stream_resp.get_data(as_text=True)
                    stream_resp.close()

                events = [
                    json.loads(line.strip()[5:].strip())
                    for line in raw_sse.splitlines()
                    if line.strip().startswith("data:")
                ]
                sources_event = next(e for e in events if e["type"] == "sources")
                streamed_text = "".join(e["token"] for e in events if e["type"] == "token")
                self.assertEqual(sources_event["sources"], [])
                self.assertEqual(sources_event["preview_files"], [])
                self.assertNotIn("[NO_ANSWER]", streamed_text)
                self.assertIn("कोई जानकारी नहीं है।", streamed_text)

                # Non-refusal timetable query still attaches valid preview_files
                with (
                    patch.object(self.engine, "retrieve", return_value=[bcom_chunk]),
                    patch.object(
                        self.engine,
                        "_chat",
                        return_value=("| Day | Period |\n| --- | --- |\n| Mon | 1 |", "groq"),
                    ),
                ):
                    ok_resp = client.post(
                        "/api/chat",
                        json={"question": "B.Com Hons Sem 1 Section B timetable"},
                    )
                    ok_data = ok_resp.get_json()
                    ok_resp.close()

                self.assertEqual(ok_data["preview_files"], ["bcom_sem1_sec_b_timetable.pdf"])

    def test_bcom_hons_sem1_section_a_natural_query_and_exact_filename_routing(self):
        norm_tokens = rag._bm25_tokens(
            rag.tokenize_text(
                rag.normalize_timetable_query("B.Com Honours section A first year first sem PDF")
            )
        )
        self.assertIn("bcom", norm_tokens)
        self.assertIn("hons", norm_tokens)
        self.assertIn("sem1", norm_tokens)
        self.assertIn("section_a", norm_tokens)

        chunks = [
            {
                "source": "bcom_hons_sem1_section_a_timetable.pdf",
                "filename": "bcom_hons_sem1_section_a_timetable.pdf",
                "source_file": "bcom_hons_sem1_section_a_timetable.pdf",
                "page": 2,
                "text": "Page 2 Faculty Workload Dr. Shalini Kumar Business Laws",
                "tokens": ["bcom", "hons", "sem1", "section_a", "faculty", "shalini", "kumar"],
            },
            {
                "source": "bcom_hons_sem1_section_a_timetable.pdf",
                "filename": "bcom_hons_sem1_section_a_timetable.pdf",
                "source_file": "bcom_hons_sem1_section_a_timetable.pdf",
                "page": 1,
                "text": "Page 1 Monday Financial Accounting Room 314 Tuesday MPA",
                "tokens": ["bcom", "hons", "sem1", "section_a", "monday", "financial", "accounting"],
            },
            {
                "source": "bcom_hons_sem1_section_c_timetable.pdf",
                "filename": "bcom_hons_sem1_section_c_timetable.pdf",
                "source_file": "bcom_hons_sem1_section_c_timetable.pdf",
                "page": 1,
                "text": "B.Com Hons Sem 1 Section C Timetable Room 311",
                "tokens": ["bcom", "hons", "sem1", "section_c", "timetable", "room", "311"],
            },
            {
                "source": "bcom_hons_sem3_section_a_timetable.pdf",
                "filename": "bcom_hons_sem3_section_a_timetable.pdf",
                "source_file": "bcom_hons_sem3_section_a_timetable.pdf",
                "page": 1,
                "text": "B.Com Hons Sem 3 Section A Timetable Room 302",
                "tokens": ["bcom", "hons", "sem3", "section_a", "timetable", "room", "302"],
            },
            {
                "source": "bsc_hons_cs_sem1_syllabus.pdf",
                "filename": "bsc_hons_cs_sem1_syllabus.pdf",
                "source_file": "bsc_hons_cs_sem1_syllabus.pdf",
                "page": 1,
                "text": "Bachelor in Computer Science Semester 1 Syllabus",
                "tokens": ["bsc", "hons", "cs", "sem1", "syllabus"],
            },
        ]
        # Give section_c and sem3_section_a higher dense scores and sem1_section_a below MIN_SCORE.
        vectors = np.array([
            [0.4, 0.9165151],
            [0.4, 0.9165151],
            [0.95, 0.3122499],
            [0.92, 0.3919184],
            [0.90, 0.4358899],
        ], dtype=np.float32)
        store = VectorStore()
        store.build(chunks, vectors, config.EMBED_MODEL)
        self.engine._store = store

        for query in (
            "B.Com Honours section A first year first sem PDF",
            "bcom hons sem 1 section a timetable",
            "bcom_hons_sem1_section_a_timetable.pdf",
        ):
            with (
                patch.object(rag, "embed_query", return_value=np.array([1.0, 0.0], dtype=np.float32)),
                patch.object(config, "MIN_SCORE", 0.65),
            ):
                results = self.engine.retrieve(query, top_k=4)

            self.assertEqual(
                [c["source_file"] for c in results],
                ["bcom_hons_sem1_section_a_timetable.pdf", "bcom_hons_sem1_section_a_timetable.pdf"],
                f"Failed exact PDF match for query: {query}",
            )
            self.assertEqual([c["page"] for c in results], [1, 2])

        # Non-existent semester for an existing course must abstain rather than returning wrong sem.
        with (
            patch.object(rag, "embed_query", return_value=np.array([1.0, 0.0], dtype=np.float32)),
            patch.object(config, "MIN_SCORE", 0.65),
        ):
            missing_sem = self.engine.retrieve("bcom hons sem 2 section a timetable", top_k=4)
        self.assertEqual(missing_sem, [])

    def test_single_pdf_preview_filtering_on_timetable_and_refusal(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "college_docs"
            root.mkdir()
            for name in (
                "bcom_hons_sem1_section_a_timetable.pdf",
                "bcom_hons_sem1_section_c_timetable.pdf",
                "bcom_hons_sem3_section_a_timetable.pdf",
            ):
                (root / name).write_bytes(b"%PDF-1.4\n")

            with patch.object(config, "COLLEGE_DOCS_DIR", root):
                preview = app._preview_files(
                    [
                        {
                            "source": "bcom_hons_sem1_section_a_timetable.pdf",
                            "filename": "bcom_hons_sem1_section_a_timetable.pdf",
                            "source_file": "bcom_hons_sem1_section_a_timetable.pdf",
                            "page": 1,
                            "score": 0.95,
                        },
                        {
                            "source": "bcom_hons_sem1_section_c_timetable.pdf",
                            "filename": "bcom_hons_sem1_section_c_timetable.pdf",
                            "source_file": "bcom_hons_sem1_section_c_timetable.pdf",
                            "page": 1,
                            "score": 0.6,
                        },
                    ],
                    answer="| Day | Period |\n| --- | --- |\n| Monday | FA |",
                    question="B.Com Honours section A first year first sem PDF",
                    use_rag=True,
                )
                self.assertEqual(preview, ["bcom_hons_sem1_section_a_timetable.pdf"])

                refusal_preview = app._preview_files(
                    [
                        {
                            "source": "bcom_hons_sem1_section_a_timetable.pdf",
                            "filename": "bcom_hons_sem1_section_a_timetable.pdf",
                            "source_file": "bcom_hons_sem1_section_a_timetable.pdf",
                            "page": 1,
                            "score": 0.95,
                        },
                    ],
                    answer=config.REFUSAL_MESSAGE,
                    question="clg me samoshe ki price kya hai",
                    use_rag=True,
                )
                self.assertEqual(refusal_preview, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
