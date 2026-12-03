"""Focused tests for the offline PDF-to-Chroma path."""

from __future__ import annotations

import gc
import tempfile
import unittest
import uuid
from pathlib import Path

import pymupdf

from document_pipeline import chunk_pages, document_id, extract_pages
from local_rag import DEFAULT_EMBEDDING_MODEL, ChromaDocumentStore, LocalEmbedder
from qa_engine import (
    ABSTENTION,
    DEFAULT_QWEN_PATH,
    citation_labels,
    generate_grounded_answer,
    retrieve_and_answer,
    _answer_terms_are_in_evidence,
    _attach_verified_citations,
    _strict_extractive_fallback,
)


def make_pdf() -> bytes:
    pdf = pymupdf.open()
    first = pdf.new_page()
    first.insert_text(
        (72, 72),
        "Acceptance of Necessity (AoN) is an approval step in defence procurement.",
    )
    second = pdf.new_page()
    second.insert_text(
        (72, 72),
        "The procedure requires a documented review before the next acquisition stage.",
    )
    result = pdf.tobytes()
    pdf.close()
    return result


class ConstantEmbedder:
    def encode(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


class EmptyStore:
    def search(self, query_embedding: list[float], top_k: int = 4) -> list[dict]:
        return [{
            "text": "A weakly related passage.",
            "metadata": {"document_name": "sample.pdf", "page": 1},
            "similarity": 0.10,
        }]


class KnownAnswerStore:
    def search(self, query_embedding: list[float], top_k: int = 4) -> list[dict]:
        return [{
            "text": "Acceptance of Necessity (AoN) means formal approval to proceed with an acquisition case.",
            "metadata": {"document_name": "sample.pdf", "page": 1},
            "similarity": 0.95,
        }]


class IndexedDefinitionStore:
    def search(self, query_embedding: list[float], top_k: int = 4) -> list[dict]:
        return [{
            "text": "A later section refers to the AoN according authority.",
            "metadata": {"document_name": "sample.pdf", "page": 44},
            "similarity": 0.95,
        }]

    def search_phrase(self, phrase: str, limit: int = 100) -> list[dict]:
        self.phrase = phrase
        return [
            {
                "text": "The procedure discusses Acceptance of Necessity at this stage.",
                "metadata": {"document_name": "sample.pdf", "page": 44},
                "similarity": 1.0,
            },
            {
                "text": "Acceptance of Necessity (AoN) is the approval step.",
                "metadata": {"document_name": "sample.pdf", "page": 1},
                "similarity": 1.0,
            },
        ]


class PipelineTests(unittest.TestCase):
    def test_pdf_extraction_preserves_one_based_pages(self):
        pages = extract_pages(make_pdf())
        self.assertEqual([page["page"] for page in pages], [1, 2])
        self.assertIn("Acceptance of Necessity", pages[0]["text"])
        self.assertIn("documented review", pages[1]["text"])

    def test_chunks_preserve_page_and_document_metadata(self):
        pages = [
            {"page": 3, "text": "AoN procurement term. " * 120},
            {"page": 4, "text": "SQR requirement text. " * 80},
        ]
        chunks = chunk_pages(pages, "policy.pdf", "doc-hash", chunk_size=300, overlap=40)
        self.assertGreater(len(chunks), 2)
        self.assertEqual({chunk["document_name"] for chunk in chunks}, {"policy.pdf"})
        self.assertEqual({chunk["page"] for chunk in chunks}, {3, 4})
        self.assertTrue(all(chunk["text"] for chunk in chunks))

    @unittest.skipUnless(DEFAULT_EMBEDDING_MODEL.is_dir(), "local embedding model is not installed")
    def test_local_embedding_generation_and_chroma_retrieval(self):
        pdf_bytes = make_pdf()
        pages = extract_pages(pdf_bytes)
        doc_id = document_id(pdf_bytes)
        chunks = chunk_pages(pages, "sample.pdf", doc_id)
        embedder = LocalEmbedder()
        embeddings = embedder.encode([chunk["text"] for chunk in chunks])
        self.assertEqual(len(embeddings), len(chunks))
        self.assertEqual(len(embeddings[0]), 384)

        path = Path(tempfile.gettempdir()) / f"defence-chroma-test-{uuid.uuid4().hex}"
        store = ChromaDocumentStore(path=path, collection_name=f"test_{uuid.uuid4().hex}")
        store.add_document(chunks, embeddings)
        self.assertEqual(store.count(), len(chunks))
        hits = store.search(embedder.encode(["What is Acceptance of Necessity?"])[0], top_k=2)
        self.assertTrue(hits)
        self.assertEqual(hits[0]["metadata"]["document_name"], "sample.pdf")
        self.assertEqual(hits[0]["metadata"]["page"], 1)
        self.assertIn("sample.pdf, PDF page 1", citation_labels(hits))
        phrase_hits = store.search_phrase("Acceptance of Necessity")
        self.assertEqual(phrase_hits[0]["metadata"]["page"], 1)
        del store
        gc.collect()

    def test_weak_retrieval_abstains_without_calling_a_model(self):
        result = retrieve_and_answer(
            "What is the capital of France?",
            EmptyStore(),
            ConstantEmbedder(),
        )
        self.assertEqual(result["answer"], ABSTENTION)
        self.assertEqual(result["hits"], [])

    def test_source_citations_include_filename_and_page(self):
        labels = citation_labels([
            {"metadata": {"document_name": "dap.pdf", "page": 17}},
            {"metadata": {"document_name": "dap.pdf", "page": 17}},
            {"metadata": {"document_name": "order.pdf", "page": 4}},
        ])
        self.assertEqual(labels, ["dap.pdf, PDF page 17", "order.pdf, PDF page 4"])
        cited = _attach_verified_citations("Fact one. Fact two.", [
            {"metadata": {"document_name": "dap.pdf", "page": 17}},
        ])
        self.assertEqual(cited.count("[Document:"), 2)

    @unittest.skipUnless(DEFAULT_QWEN_PATH.is_dir(), "local Qwen model is not installed")
    def test_local_llm_workflow_answers_with_a_source_citation(self):
        from unittest.mock import patch

        with patch("qa_engine._ollama_answer", return_value=None):
            answer, backend = generate_grounded_answer(
                "Summarize this passage in one sentence.",
                [{
                    "text": "Acceptance of Necessity (AoN) means formal approval to proceed with an acquisition case.",
                    "metadata": {"document_name": "sample.pdf", "page": 1},
                    "similarity": 0.95,
                }],
            )
        self.assertTrue(answer.strip())
        self.assertIn("Qwen", backend)

    def test_acronym_expansion_requires_an_exact_retrieved_definition(self):
        result = retrieve_and_answer(
            "What does AoN stand for?",
            KnownAnswerStore(),
            ConstantEmbedder(),
        )
        self.assertIn("Acceptance of Necessity", result["answer"])
        self.assertIn("sample.pdf, PDF page 1", result["citations"])
        self.assertEqual(result["backend"], "Explicit definition from retrieved passage")

    def test_acronym_definition_search_finds_exact_pair_outside_top_vector_hits(self):
        store = IndexedDefinitionStore()
        result = retrieve_and_answer(
            "What does AoN stand for?",
            store,
            ConstantEmbedder(),
        )
        self.assertIn("Acceptance of Necessity", result["answer"])
        self.assertIn("PDF page: 1", result["answer"])
        self.assertEqual(result["hits"][0]["metadata"]["page"], 1)
        self.assertEqual(result["backend"], "Explicit definition from retrieved passage")
        self.assertEqual(store.phrase, "Acceptance of Necessity")

    def test_grounding_guard_rejects_new_factual_terms(self):
        hit = {
            "text": "Acceptance of Necessity (AoN) is the formal approval for acquisition.",
            "metadata": {"document_name": "sample.pdf", "page": 1},
        }
        self.assertTrue(_answer_terms_are_in_evidence("AoN is formal approval for acquisition.", [hit]))
        self.assertFalse(_answer_terms_are_in_evidence("AoN is Acquisition Object Name.", [hit]))

    def test_how_many_question_uses_complete_extractive_evidence(self):
        hit = {
            "text": "Two suppliers returned the questionnaire by 24 February 2025.",
            "metadata": {"document_name": "sample.pdf", "page": 3},
        }
        result = _strict_extractive_fallback(
            "How many suppliers returned the questionnaire?",
            [hit],
        )
        self.assertIsNotNone(result)
        self.assertIn("Two suppliers returned", result[0])
        self.assertIn("PDF page: 3", result[0])

    def test_extractive_fallback_cites_the_page_that_contains_its_sentence(self):
        from unittest.mock import patch

        class OrderedHitsStore:
            def search(self, query_embedding, top_k=4):
                return [
                    {
                        "text": "The sample file introduces the fictional process.",
                        "metadata": {"document_name": "sample.pdf", "page": 1},
                        "similarity": 0.95,
                    },
                    {
                        "text": "Two suppliers returned the questionnaire by 24 February 2025.",
                        "metadata": {"document_name": "sample.pdf", "page": 3},
                        "similarity": 0.90,
                    },
                ]

        with patch(
            "qa_engine.generate_grounded_answer",
            return_value=("The policy says 99 suppliers.", "Test model"),
        ):
            result = retrieve_and_answer(
                "How many suppliers returned the questionnaire?",
                OrderedHitsStore(),
                ConstantEmbedder(),
            )
        self.assertIn("Two suppliers returned", result["answer"])
        self.assertIn("PDF page: 3", result["answer"])
        self.assertNotIn("PDF page: 1", result["answer"])


if __name__ == "__main__":
    unittest.main()
