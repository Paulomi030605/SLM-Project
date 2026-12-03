# Model card: Offline Defence Document Assistant MVP

**Prepared:** 3 December 2026  
**System status:** Prototype using unmodified pretrained models. No project fine-tuning has been performed.

## Summary

This model card describes the local model components used by the Offline Defence Document Assistant. The default text generator is Qwen2.5-0.5B-Instruct loaded from a local snapshot. The retrieval embedder is `sentence-transformers/all-MiniLM-L6-v2`. Ollama can optionally provide a local generation backend; if used, its model and version must be recorded separately because the application accepts the locally available Ollama model.

The application is a retrieval-augmented document assistant. It is not itself a newly trained foundation model, and no adapter or fine-tuned weights are included in this package.

## Model components and provenance

### Text generation

- **Model:** `Qwen/Qwen2.5-0.5B-Instruct`
- **Pinned revision:** `7ae557604adf67be50417f59c2c2f167def9a775`
- **Local snapshot directory:** `models/Qwen2.5-0.5B-Instruct-7ae5576/`
- **Use:** Generate short answers from retrieved document excerpts.
- **Runtime:** Transformers/PyTorch on CPU by default; Ollama is an optional alternative.
- **Project training:** None. The model weights are unmodified. No fine-tuning corpus or adapter is included.
- **Upstream licence:** The upstream model card declares Apache-2.0. Preserve the upstream licence file with any locally transferred model snapshot.
- **Upstream model card:** [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

### Embeddings

- **Model:** `sentence-transformers/all-MiniLM-L6-v2`
- **Pinned revision:** `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
- **Output:** 384-dimensional sentence embeddings, normalized by the application.
- **Use:** Embed document chunks and questions for local ChromaDB retrieval.
- **Upstream licence:** The upstream model card declares Apache-2.0.
- **Upstream model card:** [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

## Intended use

- Local search and question answering over documents the user is authorized to process.
- Demonstrations using public, non-classified documents or the included fictional sample PDF.
- Summarizing retrieved evidence with citations for human review.

## Out-of-scope use

- Making acquisition, vendor-selection, eligibility, or other government decisions.
- Treating generated text as an authoritative policy interpretation without checking the cited source.
- Processing classified, personal, or otherwise restricted information without an approved deployment and handling review.
- Using DAP 2020 or other sources with unresolved reuse permissions for training, evaluation-data generation, or redistribution.
- Claiming this project trained, fine-tuned, or validated the base model for defence procurement.

## System behavior

The app extracts PDFs page by page, chunks within page boundaries, embeds locally, and retrieves passages from a persistent local Chroma database. A local generator is given retrieved excerpts as context. The application asks it to answer only from those excerpts, checks for unsupported terms and incomplete output, attaches citations from stored metadata, and returns a not-found answer when retrieval is weak. Exact acronym expansions require the retrieved passage to contain the expansion paired with the acronym.

The local source PDF and model weights are not sent to a hosted API by the configured MVP flow. If Ollama is used, the app contacts the local Ollama service. Telemetry is disabled in Streamlit and Chroma configuration.

## Data and training

- No project training or fine-tuning was performed.
- No project-owned model weights are included.
- The 100-item evaluation set supplied with this package is self-authored synthetic data, marked `split=test` and `training_use=false`; it must remain separate from any future training data.
- The local source registry lists provenance and unresolved document permissions. Real source documents are excluded from this submission package.

## Evaluation

- The current unit suite has 11 tests and all passed in the prepared local environment.
- A local smoke test indexed 1,562 chunks from a 691-page reference PDF; one acronym query produced a page citation and one unrelated query abstained.
- The four-page synthetic demo was indexed end to end; two answerable questions returned the expected page citations and a missing-winner question abstained.
- The 100 synthetic evaluation cases have not yet been run through the full app.
- No representative task accuracy, hallucination rate, robustness score, or latency benchmark is claimed.

These checks establish basic workflow behavior only. They do not demonstrate domain reliability or readiness for operational use.

## Known limitations and risks

- A 0.5B-parameter generator may miss context, misread complex tables, or produce incomplete answers.
- Semantic retrieval can miss a relevant passage or retrieve a nearby but insufficient one.
- PDF extraction and OCR may alter figures, headings, or table relationships.
- A citation identifies retrieved evidence; it does not prove the answer is fully supported.
- Synthetic test cases are useful for development checks but do not represent real policy documents.
- CPU generation may be slow. Quantization and its quality impact have not been benchmarked for this MVP.

## Privacy, security, and licensing

The MVP stores extracted text and embeddings locally in `data/chroma_db/`. Treat this index as source document data. Local execution does not replace access control, endpoint protection, or document-handling approvals.

The two upstream model cards above declare Apache-2.0; keep their licence notices with any copied model files. No licence has been selected for the application repository itself. The reuse terms of the local defence/government reference documents remain unverified and those files are not distributed here.

## Reporting and maintenance

Record model names, immutable revisions, runtime backend, source-document permissions, test-set version, and results when updating the application. If the Ollama model changes, update this card with its exact model tag/digest and licence before sharing results.
