"""Comprehensive tests for rag_engine.py and app.py UI flows."""

from __future__ import annotations

import io
import unittest
from unittest.mock import patch

import docx
from streamlit.testing.v1 import AppTest

import rag_engine


class TestRagEngine(unittest.TestCase):
    def test_parallel_ingestion_and_dedup(self):
        doc_bytes = io.BytesIO()
        d = docx.Document()
        d.add_paragraph("Folio supports multithreaded ingestion for faster document indexing.")
        tbl = d.add_table(rows=1, cols=2)
        tbl.cell(0, 0).text = "Latency"
        tbl.cell(0, 1).text = "Under 20ms local search"
        d.save(doc_bytes)

        payload = [
            ("guide.docx", doc_bytes.getvalue()),
            ("notes.md", b"# Architecture\n\nBM25 and hashed n-grams run in NumPy.\n\nGroq provides sub-second streaming."),
            ("notes_copy.md", b"# Architecture\n\nBM25 and hashed n-grams run in NumPy.\n\nGroq provides sub-second streaming."),
            ("empty.txt", b"   \n\n  "),
        ]

        results, total_ms = rag_engine.ingest_files_parallel(payload, existing_doc_ids=set(), chunk_size=500, overlap=50)
        self.assertGreaterEqual(total_ms, 0.0)
        self.assertEqual([r.status for r in results], ["indexed", "indexed", "duplicate", "empty"])
        self.assertTrue(any("Latency | Under 20ms" in c["text"] for c in results[0].chunks))

    def test_hybrid_index_search_and_filter(self):
        chunks = [
            {"doc_id": "d1", "doc": "alpha.txt", "page": None, "text": "Quantum encryption keys rotate every 24 hours for security."},
            {"doc_id": "d2", "doc": "beta.txt", "page": 2, "text": "Quarterly revenue grew 35 percent in APAC markets."},
            {"doc_id": "d1", "doc": "alpha.txt", "page": None, "text": "Backup nodes synchronize asynchronously using worker threads."},
        ]
        idx = rag_engine.HybridIndex()
        idx.build(chunks)

        hits = idx.search("quantum encryption rotation", top_k=3, min_score=0.05)
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0].index, 0)

        filtered = idx.search("quantum encryption", top_k=3, min_score=0.01, allowed_doc_ids={"d2"})
        for h in filtered:
            self.assertEqual(chunks[h.index]["doc_id"], "d2")

        hl = rag_engine.highlight_passage_html(chunks[0]["text"], "quantum encryption")
        self.assertIn('<mark class="fo-hl">Quantum</mark>', hl)

    def test_followup_heuristic_and_provider_detect(self):
        self.assertEqual(rag_engine.detect_provider_from_key("gsk_12345"), "Groq")
        self.assertEqual(rag_engine.detect_provider_from_key("AIzaSy123"), "Gemini")
        self.assertIsNone(rag_engine.detect_provider_from_key("other"))

        hist = [{"role": "user", "content": "What is Folio?"}, {"role": "assistant", "content": "A RAG tool."}]
        self.assertTrue(rag_engine.needs_followup_rewrite("How fast is it?", hist))
        self.assertFalse(rag_engine.needs_followup_rewrite("What authentication headers does the Gemini REST API require for streaming?", hist))

    def test_clean_think_stream(self):
        tokens = list(rag_engine._clean_think_stream(["<thi", "nk>internal", " thought</think>\nFinal ", "answer."]))
        self.assertEqual("".join(tokens), "Final answer.")

    def test_error_explanation(self):
        self.assertIn("Authentication failed", rag_engine.explain_error(RuntimeError("401 invalid_api_key"), "Groq"))
        self.assertIn("Rate limit", rag_engine.explain_error(RuntimeError("429 RESOURCE_EXHAUSTED"), "Gemini"))

    def test_missing_httpx_and_groq_fallback(self):
        with patch.object(rag_engine, "httpx", None), patch.object(rag_engine, "Groq", None):
            self.assertIsNone(rag_engine.get_groq_client("gsk_test"))
            client = rag_engine.get_http_client()
            # Falls back cleanly to requests.Session (or None for stdlib urllib) without raising
            self.assertTrue(client is None or hasattr(client, "post"))


class TestAppFlows(unittest.TestCase):
    def test_theme_provider_explorer_and_chat_flows(self):
        at = AppTest.from_file("app.py", default_timeout=10)
        at.run()
        self.assertFalse(at.exception, f"Initial run exception: {at.exception}")

        # 1. Switch across all new themes
        for theme_name in ("Solarized Ivory", "Crimson Onyx", "Nordic Glacier", "Emerald Nocturne"):
            at.sidebar.selectbox[0].set_value(theme_name).run()
            self.assertEqual(at.session_state["theme"], theme_name)
            self.assertFalse(at.exception)

        # 2. Paste Groq key -> auto-detect Groq
        at.sidebar.text_input[0].set_value("gsk_test_key_12345").run()
        self.assertEqual(at.session_state["provider"], "Groq")

        # 3. Verify Key flow (patch rag_engine since AppTest executes app.py in isolated namespace)
        with patch("rag_engine.test_provider_connection", return_value=(True, 42.0, "Connected to Groq in 42 ms")):
            verify_btn = [b for b in at.sidebar.button if b.label == "Verify Key"][0]
            verify_btn.click().run()
        self.assertEqual(at.session_state["conn_status"][0], True)

        # 4. Populate indexed documents via backend and verify Explorer + Chat flows
        res, _ = rag_engine.ingest_files_parallel(
            [
                ("architecture.md", b"Folio uses a multithreaded HybridIndex with BM25 and hashed n-grams for instant search."),
                ("limits.txt", b"Maximum chunk size is 2000 characters and default top-k is 5 passages."),
            ],
            existing_doc_ids=set(),
        )
        at.session_state["docs"] = {
            r.doc_id: {"name": r.name, "pages": 1, "passages": r.passages, "chars": r.chars, "ms": 3.0}
            for r in res
        }
        all_chunks = [c for r in res for c in r.chunks]
        at.session_state["chunks"] = all_chunks
        idx = rag_engine.HybridIndex()
        idx.build(all_chunks)
        at.session_state["index"] = idx
        at.run()
        self.assertFalse(at.exception)

        # 5. Switch to Explorer & Instant Search and search locally
        at.main.radio[0].set_value("Explorer & Instant Search").run()
        self.assertFalse(at.exception)
        at.main.text_input[0].set_value("multithreaded HybridIndex").run()
        self.assertFalse(at.exception)
        self.assertTrue(any("matching passage" in c.value for c in at.caption))

        # 6. Switch back to Ask & Chat and test chat input + Regenerate + Clear Chat
        at.main.radio[0].set_value("Ask & Chat").run()
        with patch("rag_engine.stream_rag_answer", return_value=iter(["Folio uses a **multithreaded** HybridIndex [1]."])):
            at.chat_input[0].set_value("How does Folio search?").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["messages"]), 2)
        self.assertIn("HybridIndex", at.session_state["messages"][1]["content"])
        self.assertGreaterEqual(len(at.session_state["messages"][1]["sources"]), 1)

        # Regenerate Last Answer flow
        with patch("rag_engine.stream_rag_answer", return_value=iter(["Regenerated: BM25 + N-gram HybridIndex [1]."])):
            regen_btn = [b for b in at.main.button if b.label == "Regenerate Last Answer"][0]
            regen_btn.click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["messages"]), 2)
        self.assertIn("Regenerated", at.session_state["messages"][1]["content"])

        # Clear Chat flow
        clear_btn = [b for b in at.sidebar.button if b.label == "Clear Chat"][0]
        clear_btn.click().run()
        self.assertEqual(len(at.session_state["messages"]), 0)
        self.assertFalse(at.exception)

        # Quick Prompt click flow
        with patch("rag_engine.stream_rag_answer", return_value=iter(["Summary: multithreaded HybridIndex [1]."])):
            sg_btn = [b for b in at.main.button if b.label == "Summarize the key points"][0]
            sg_btn.click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["messages"]), 2)
        self.assertIn("Summary", at.session_state["messages"][1]["content"])

        # Clear All Documents flow
        clear_docs_btn = [b for b in at.sidebar.button if b.label == "Clear All Documents"][0]
        clear_docs_btn.click().run()
        self.assertEqual(len(at.session_state["docs"]), 0)
        self.assertEqual(len(at.session_state["chunks"]), 0)
        self.assertFalse(at.exception)


if __name__ == "__main__":
    unittest.main(verbosity=2)
