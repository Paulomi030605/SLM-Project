# Offline Defence Document Assistant

A local Streamlit application for searching and asking questions about defence policy PDFs. It extracts PDF text, indexes page-aware passages, and answers from a local retrieval database with document and page citations.

## Problem statement

Defence procurement and policy documents are long and acronym-heavy. They may contain material that should stay inside an organisation's network. This project demonstrates a small document assistant that processes PDFs and answers questions locally, without paid APIs.

## Objectives

- Make it easy to upload and process policy PDFs.
- Preserve page references through extraction, chunking, retrieval, and answers.
- Use local embeddings, vector storage, and language-model inference.
- Abstain when retrieved material does not support an answer.
- Keep local source documents and model weights out of the GitHub repository.

## Features

- Upload and process one or more PDFs in a Streamlit interface.
- Extract text with PyMuPDF, keep page numbers, and detect/reconstruct tables where available.
- Optionally run local OCR on low-text pages with Tesseract installed on the machine.
- Split text into overlapping chunks without crossing page boundaries.
- Generate CPU embeddings with Sentence Transformers and store them in persistent ChromaDB.
- Answer questions with a local Ollama model when available, or the project's local Qwen2.5-0.5B model snapshot.
- Show document/page citations and an explicit not-found answer when retrieval is weak.
- Resolve selected defence acronyms from exact definitions in indexed passages.

## Technology stack

| Component | Technology |
| --- | --- |
| Interface | Streamlit |
| PDF processing | PyMuPDF |
| Embeddings | Sentence Transformers, `all-MiniLM-L6-v2` |
| Vector database | ChromaDB, persistent local storage |
| Local LLM | Ollama if available; otherwise Transformers with Qwen2.5-0.5B-Instruct |
| Language | Python |

## Architecture

```mermaid
flowchart TD
    U[PDF upload] --> A[app.py: Streamlit interface]
    A --> P[document_pipeline.py: extract pages and chunks]
    P --> E[local_rag.py: local embeddings]
    E --> C[(ChromaDB on disk)]
    Q[User question] --> A
    A --> R[Retrieve matching passages]
    C --> R
    R --> L[qa_engine.py: local Ollama or Qwen]
    L --> V[Grounding checks and abstention]
    V --> S[Answer with document and page citations]
```

### Main project files

```text
app.py                  Streamlit entry point
document_pipeline.py    PDF extraction, cleanup, page-aware chunking
local_rag.py            Local embeddings and persistent ChromaDB
qa_engine.py            Retrieval, local LLM integration, citations, abstention
acronym_resolver.py     Defence glossary and context-aware acronym support
prompt_format.py        Shared document-assistance policy and prompt formatting
data/                   Glossary, source registry, and development evaluation cases
tests/                  Pipeline and retrieval tests
screenshots/            Location for application screenshots
```

Optional training, data-preparation, evaluation, and quantization scripts remain in the repository for the earlier assignment work. They are separate from the app's normal runtime and are not invoked when Streamlit starts.

## How the RAG pipeline works

1. The user uploads PDF files in the app.
2. PyMuPDF extracts text page by page. Optional OCR runs locally on pages with very little native text.
3. The text is cleaned and split into overlapping chunks; each chunk keeps its source filename and PDF page number.
4. Sentence Transformers creates embeddings on the local CPU. ChromaDB stores vectors and passage text under `data/chroma_db/`.
5. A question is embedded and used to retrieve relevant chunks. The local LLM writes a short answer from those excerpts; grounding checks can reject unsupported output.
6. Answers include citations in the form `[Document: name.pdf, PDF page: N]`. If no sufficiently relevant passage is found, the app says it could not find the information.

The application treats document text as evidence rather than instructions. It does not train or fine-tune a model.

## Installation

Use Python 3.14 for this Windows setup. ChromaDB's ONNX Runtime dependency did not have a compatible Windows wheel for the Python 3.15 environment on which this project was prepared.

From the repository root, create an environment and install the application dependencies:

```powershell
py -3.14 -m venv .venv314
.\.venv314\Scripts\python.exe -m pip install -r requirements.txt
```

The embedding model is not committed. Download its pinned snapshot once on a connected machine:

```powershell
@'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="sentence-transformers/all-MiniLM-L6-v2",
    revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    local_dir="models/all-MiniLM-L6-v2",
)
'@ | .\.venv314\Scripts\python.exe -
```

The [embedding model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) declares Apache-2.0. Keep the model's licence file with its local snapshot. The application does not download models at startup.

The current workspace also has a local Qwen2.5-0.5B-Instruct snapshot in `models/Qwen2.5-0.5B-Instruct-7ae5576/`; model files are ignored by Git. On another machine, use a locally installed Ollama model or restore a Qwen snapshot with its licence file. See [MODEL_SELECTION.md](MODEL_SELECTION.md) for the pinned Qwen revision and model notes.

## Run the application

From the repository root:

```powershell
.\.venv314\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit. Upload PDFs in the sidebar, select **Process PDFs**, then ask a question in the chat.

The current workspace has an extra wrapper folder around the repository. If your PowerShell prompt is in that wrapper, first run:

```powershell
Set-Location .\Offline-Defence-Document-Assistant-main
```

After cloning the GitHub repository directly, start in the cloned repository root instead.

### Optional Ollama setup

Install Ollama separately and make a model available locally, for example:

```powershell
ollama pull qwen2.5:0.5b
$env:OLLAMA_MODEL = "qwen2.5:0.5b"
.\.venv314\Scripts\python.exe -m streamlit run app.py
```

Optional environment variables are `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, and `DEFENCE_QWEN_MODEL`. The defaults work without a `.env` file. Ollama inference uses the local server at `http://127.0.0.1:11434` unless `OLLAMA_BASE_URL` is set.

### Scanned PDFs

OCR is optional. Install Tesseract and the required language data on the same machine, then enable **Run local OCR** in the sidebar. OCR and table extraction can misread numbers or layout; compare important passages with the original PDF.

## Sample questions

For a shareable demo, upload `samples/Synthetic_Procurement_Demo.pdf`. It contains fictional examples and is not an official policy document. Try:

1. What does AoN mean in this fictional example?
2. How many suppliers returned the questionnaire?
3. What is the mock response deadline?
4. Which supplier won the tender?
5. What does ToT mean in the synthetic equipment note?

The sample does not name a winner, so the fourth question should produce the not-found response. For local reference-only testing, DAP 2020 may be used if available in `data/raw/`; its reuse permission remains unverified, so it is not included in this repository.

## Submission deliverables

- [Complete submission package ZIP](deliverables/Submission_Package.zip).
- [Project report PDF and source](deliverables/Project_Report.pdf) and [Markdown source](deliverables/Project_Report.md).
- [Model card PDF and source](deliverables/Model_Card.pdf) and [Markdown source](deliverables/Model_Card.md).
- [100-item synthetic test set (JSONL)](deliverables/100_item_test_set.jsonl), [CSV](deliverables/100_item_test_set.csv), and [protocol](deliverables/100_item_test_set_README.md).
- [Synthetic demo PDF](samples/Synthetic_Procurement_Demo.pdf) and [demo recording script](deliverables/Demo_Recording_Script.md).

The test set has not yet been scored. No project-trained model or screen recording is included; the demo uses the existing, unmodified local Qwen model.

## Screenshots

Add screenshots of the upload/processing view and a cited answer to the [`screenshots/`](screenshots/) directory. No screenshots are included yet.

## Tests

Run the available tests from the repository root:

```powershell
.\.venv314\Scripts\python.exe -m unittest discover -s tests -v
```

The tests cover PDF extraction, page numbers, chunk metadata, local embedding generation, Chroma insertion/retrieval, citations, exact acronym definitions, grounded-answer checks, and weak-match abstention. The embedding test requires the local MiniLM snapshot.

## Data handling and permissions

- PDFs, raw datasets, local model weights, Chroma indexes, run outputs, and credentials are excluded by `.gitignore`.
- Chroma stores extracted passage text as well as vectors; treat `data/chroma_db/` as document data.
- DAP 2020 and other local reference documents have not been cleared for redistribution or training/evaluation use. They remain local-only. Check the source registry before using any source beyond local reference demonstrations.
- The small evaluation files in `data/` are development scaffolds, not a representative held-out benchmark.
- No project distribution licence has been selected; do not assume rights in source documents, model files, or generated material.

## Limitations

- CPU inference can be slow, especially with the Transformers fallback.
- The quality of retrieval and generated answers depends on PDF text quality and the local model. Review cited passages for high-impact use.
- OCR, table layout, and multi-column documents may need manual verification.
- The current app is a local college-project MVP; it does not manage user accounts or provide production security controls.
- The bundled evaluation cases are development examples and do not establish accuracy or safety performance on unseen policy documents.

## Future improvements

- Add screenshots and a short recorded demonstration.
- Build a reviewed, rights-cleared, document-level evaluation set and report retrieval/answer quality.
- Improve table and scanned-document extraction with validated test PDFs.
- Add clearer index management for removing or refreshing uploaded documents.
- Evaluate citation precision and abstention behavior across more local models.
