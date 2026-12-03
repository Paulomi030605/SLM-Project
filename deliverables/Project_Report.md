# Offline Defence Document Assistant

## Project report

**Prepared:** 3 December 2026  
**Project type:** College project, local document-assistant MVP  
**Status:** Working prototype; no fine-tuned model or production evaluation is claimed.

## Abstract

The Offline Defence Document Assistant is a local Streamlit application for uploading defence and public-policy PDFs, extracting page-aware text, indexing passages, and answering questions with source citations. It uses PyMuPDF for PDF processing, Sentence Transformers for local embeddings, ChromaDB for persistent local retrieval, and a locally running language model for answer generation. When retrieval does not provide sufficient evidence, the assistant returns a not-found response.

The prototype is designed to demonstrate a privacy-conscious document workflow on a single computer. It is not an operational policy authority, procurement decision-maker, or validated defence-domain model.

## Problem statement

Procurement and policy documents can be long, use specialised terminology, and contain information that an organisation may not want to send to a hosted service. A useful demonstration system must locate relevant passages, preserve page references, and avoid presenting unsupported claims as policy.

## Objectives and scope

The project demonstrates:

- PDF upload and text extraction with one-based PDF page references.
- Page-bounded overlapping chunking and local semantic search.
- Persistent ChromaDB storage and local embeddings.
- Document-grounded question answering with source/page citations.
- A not-found response when retrieval is weak or evidence is absent.
- Local inference through Ollama when configured, otherwise the existing Qwen2.5-0.5B-Instruct snapshot.

The MVP does not train or fine-tune an LLM. The selected generator is an existing pretrained instruction model. Local documents whose reuse permission is unresolved are not included in this submission package and are not used as training or evaluation examples.

## System architecture

1. **Interface — `app.py`:** Streamlit upload, processing status, document list, chat, citations, and evidence display.
2. **PDF processing — `document_pipeline.py`:** PyMuPDF extraction, optional local OCR, text cleaning, and page-aware chunking.
3. **Embedding and storage — `local_rag.py`:** CPU Sentence Transformer embeddings and persistent ChromaDB storage.
4. **Question answering — `qa_engine.py`:** retrieval, Ollama/local Transformers selection, answer checks, citations, and abstention.
5. **Terminology and prompt scope — `acronym_resolver.py`, `prompt_format.py`:** glossary-backed terminology and document-as-evidence prompt rules.

## RAG workflow

The user uploads PDFs in Streamlit. PyMuPDF extracts each page, tables are reconstructed where supported, and optional Tesseract OCR can process pages with little selectable text. Text is cleaned and divided into overlapping chunks that do not cross page boundaries. Each chunk is embedded locally and stored in ChromaDB with its document name and PDF page.

For a question, the same embedding model encodes the query. ChromaDB returns the nearest passages. The local model receives only those passages as answer context. The application applies grounding checks, attaches citations from retrieved metadata, and abstains when evidence is missing or retrieval is weak. Acronym expansions are returned directly only when the indexed passage contains the exact expansion with the requested acronym.

## Technology stack

- Python 3.14 for the verified Windows setup.
- Streamlit 1.68.0.
- PyMuPDF 1.28.2.
- Sentence Transformers 6.3.0 with `all-MiniLM-L6-v2` (384-dimensional embeddings).
- ChromaDB 1.5.9.
- Transformers 5.25.1 and PyTorch 2.15.0 for the local Qwen fallback.
- Ollama is optional; it is not required when the local Qwen snapshot is available.

## Data handling and source permissions

PDFs under `data/raw/`, local model weights, the persistent vector database, and generated run data are excluded by `.gitignore`. The vector database stores extracted passage text as well as vectors, so it should be handled with the same care as the source files.

The project's source registry records provenance and permission notes. DAP 2020 and the local parliamentary source documents have not been cleared for redistribution or training/evaluation use. They remain local references only. The report and the supplied test set do not reproduce their text. The test set is self-authored synthetic material.

## Implementation and user workflow

1. Create a Python 3.14 environment and install `requirements.txt`.
2. Download the pinned embedding model on a connected machine and place it under `models/all-MiniLM-L6-v2/`.
3. Restore the local Qwen snapshot or configure a local Ollama model.
4. Start Streamlit, upload a PDF, and select **Process PDFs**.
5. Ask a question and inspect the cited file/page and retrieved evidence.

The included synthetic demo PDF can be used for a shareable demonstration without exposing the local reference PDFs.

## Testing and observed results

The current automated suite contains 11 tests. All 11 passed on the prepared Windows/Python 3.14 environment. Coverage includes PDF extraction and page numbering, chunk metadata, local embedding generation, Chroma insertion/retrieval, citations, acronym grounding, unsupported-term rejection, how-many fact extraction, and abstention on weak retrieval. `pip check` reported no broken requirements, and all 16 Python files compiled.

A separate local smoke test extracted a 691-page reference PDF, generated 1,562 chunks, indexed them, returned an acronym definition with a page citation, and abstained on an unrelated question. The included four-page synthetic sample was also indexed end to end: the AoN and supplier-count questions returned the expected citations, and the missing-winner question abstained. These are smoke checks, not a benchmark; the real reference PDF is not included in this package.

The included 100-item test set is synthetic and has not yet been scored against the application. No accuracy, hallucination-rate, or latency score is claimed from that set.

## Limitations

- The small local generator can be slow on CPU and can produce weak answers; review citations against source passages.
- OCR and table extraction can misread structure, numbers, or multi-column layouts.
- Retrieval quality depends on chunking, embeddings, document quality, and the question wording.
- The synthetic evaluation set does not establish performance on real procurement documents.
- A local application is not automatically a secure production deployment; this MVP has no authentication or multi-user controls.
- The project itself has no distribution licence selected. Model and source-document licences must be checked separately.

## Future work

- Record a short demonstration using the included synthetic PDF.
- Run and review the 100 synthetic evaluation cases; report category-level results without treating them as real-policy accuracy.
- Build a separate rights-cleared, representative evaluation corpus before measuring domain performance.
- Improve OCR/table verification and add index removal/refresh controls.
- Capture application screenshots and add them under `screenshots/`.

## Reproducibility

From the repository root, run:

```powershell
.\.venv314\Scripts\python.exe -m pip install -r requirements.txt
.\.venv314\Scripts\python.exe -m streamlit run app.py
.\.venv314\Scripts\python.exe -m unittest discover -s tests -v
```

See the repository [README](../README.md) for model setup and current-workspace folder instructions.
