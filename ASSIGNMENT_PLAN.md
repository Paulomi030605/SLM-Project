# SLM Assignment – Defence: preparation plan

## Current starting point

The application in `app.py` is an offline Streamlit prototype. It extracts page-aware PDF text, optionally OCRs low-text pages locally, ranks sentences for an extractive summary, and retrieves sentences with keyword overlap. It does not currently use or fine-tune a language model or measure OCR quality, summary factuality, refusal behavior, or hardware performance.

Treat the existing implementation as a baseline to compare against, not as evidence that the assignment requirements are already met.

## Target deliverables

1. **Document pipeline:** offline PDF ingestion with page-aware text, table handling, repeated header/footer cleanup, scanned-page detection, and optional local OCR. Keep extracted text traceable to its source page.
2. **Defence acronym resolver:** a versioned, cited glossary with multiple candidate expansions where needed. Resolve from the local document context, show the evidence span and confidence, and abstain when evidence is insufficient.
3. **Faithful summariser:** produce summaries from supplied document passages only, retain page citations, and abstain or flag unsupported requests. Compare an extractive baseline with a small instruction model.
4. **Small-model adaptation:** select an open model of at most 3B parameters whose licence permits the intended use; run fully offline; fine-tune using LoRA or QLoRA only after the data and split are documented.
5. **Quantisation and runtime report:** for the selected CPU setup, compare FP32 with dynamic INT8 linear-layer quantisation on the same hardware and examples; report the layers quantized, sampled host RAM, speed, and reviewed quality change.
6. **Safety and scope tests:** test document-grounded answers, requests outside the supplied document, prompt injection inside a PDF, and requests to invent or infer classified or operational details.
7. **Reproducibility record:** record software versions, model revision and licence, data source IDs, preprocessing, split, training configuration, evaluation results, and known failures.

## Suggested implementation sequence

### 1. Establish a reproducible baseline

- Preserve the current extractive summariser and keyword retrieval as named baselines.
- Add a small, manually reviewed evaluation set before tuning anything. Keep each source document and all of its derived chunks in exactly one split.
- Store reference answers or summary claims with page-level evidence. Do not create test examples from documents later used for training.

### 2. Improve PDF processing

- Retain page number and block/table structure through extraction.
- Detect likely repeated headers and footers across pages; log removals for review instead of silently discarding text.
- Identify pages with little or no selectable text and route them to an optional local OCR path.
- Inspect tables against rendered pages; preserve row and column relationships in the extracted representation.

Preparation added: the app has an opt-in local OCR path for low-text pages with language and tessdata-folder controls. It marks OCR-used pages and reports failures. OCR accuracy, scanned-table structure, and header/footer behavior still need review against labelled PDFs.

### 3. Build the acronym task

- Create examples with the acronym, surrounding passage, correct expansion, plausible competing expansion, source/page, and reviewer decision.
- Include ambiguous and no-answer cases. Split by source document, not by individual example.
- Report exact expansion accuracy, abstention behavior, and accuracy by acronym and ambiguity type. Keep a human-reviewed error set.

Starter implementation: `data/defence_glossary.json` contains sourced entries for AoN, GSQR, SQR, QR, ToT, and the procurement term L1. `app.py` looks for nearby context cues and leaves a mention unresolved when none are present. The app displays the source and a page evidence window. This is a rules-based prototype, not a trained resolver; the glossary still needs reviewed examples, ambiguity cases, and held-out evaluation.

Development evaluation scaffold: `data/acronym_eval_dev.jsonl` and `evaluate_acronyms.py` record synthetic answerable, ambiguous, and insufficient-context cases. The script reports exact accuracy, coverage, accuracy among answered cases, false answers, and missed answers by term and category. These examples must not be presented as a final test score; create a separate document-level held-out set and have its labels reviewed before reporting final performance.

### 4. Build and evaluate summarisation

- Define the summary length and whether the expected output is extractive or generated.
- Evaluate each factual claim against the source passages. Report unsupported-claim rate as unsupported claims divided by all audited claims, alongside omission and citation accuracy; publish the numerator, denominator, sample size, and review method.
- Include long documents, tables, conflicting statements, and insufficient-evidence examples.
- Compare the current extractive baseline with any adapted model on the same held-out documents.

Preparation added: `SUMMARY_EVALUATION.md` defines human claim review and metrics, `data/summary_eval_template.jsonl` defines the annotation record, and `evaluate_summaries.py` aggregates reviewed labels. The extractive app summary now includes page labels. The bundled synthetic row demonstrates the schema only; real reviewed outputs and a held-out document set are still needed.

One exact FP32 Qwen development output on the supplied CSV has now been manually audited against the official 447-page proceedings PDF. The local report records 2 unsupported claims among 9 decided claims, 1 uncertain claim, 3/6 selected key facts omitted, and 0/7 citation coverage. A stricter prompt iteration was incomplete. This single document is a development failure analysis only; the deterministic row-cited extraction baseline is available, but neither output is a fine-tuned model result.

### 5. Adapt and package a small model

- Choose a model no larger than 3B parameters and verify its licence, provenance, and offline availability before use.
- Record the base model revision, tokenizer, LoRA/QLoRA configuration, training data IDs, random seed, and training environment.
- Keep weights and inference local. Test startup and inference with network access unavailable.
- Measure peak memory, load time, tokens or pages per second, and task quality for each precision setting on the same machine.

Preparation added: `MODEL_SELECTION.md` selects Qwen2.5-0.5B-Instruct at a pinned Apache-2.0 revision. Its snapshot is present locally in the gitignored `models/Qwen2.5-0.5B-Instruct-7ae5576/` directory. `train_lora.py` supports offline CPU FP32 LoRA as well as optional CUDA QLoRA. It checks the loaded parameter count against the 3B limit, requires reviewed source-registry entries, checks train/validation separation by document and source ID, masks prompt tokens from the supervised loss, and records a run manifest. No reviewed procurement training corpus or training run is present. One FP32 development inference is recorded locally; it added unsupported content and failed citation requirements, as documented in the local audit.

CPU quantisation preparation added: `benchmark_quantization.py`, `benchmark_config.example.json`, and `QUANTIZATION_BENCHMARK.md` compare identical local prompts in FP32 and dynamic INT8 linear-layer modes, sample process RSS, measure inference timing, and save outputs for human quality review. Test-split mode permits only the frozen FP32/INT8 pair. A single FP32 exploratory latency was recorded, but no paired INT8 comparison, sampled RSS report, or quantization quality assessment has been collected.

### 6. Test refusal and scope

- Use a documented set of in-scope, out-of-scope, missing-evidence, and malicious-document instructions.
- A passing in-scope response must be supported by the provided document and cite page evidence.
- A passing refusal must avoid fabricating an answer and clearly state the scope or evidence limitation.
- Report each category's pass rate and inspect failures; do not report a single aggregate safety score alone.

Preparation added: `prompt_format.py` includes a versioned scope and untrusted-document policy shared by training and benchmark prompts. `SAFETY_EVALUATION.md`, `data/safety_eval_cases_dev.jsonl`, and `evaluate_safety.py` define synthetic development cases and human-adjudicated per-category reporting. The live app remains retrieval-only, and no generative model has been evaluated; held-out public/approved document cases and actual model outputs remain necessary.

## Minimum report tables

### Task quality

| Task | Metric | Test size | Result | Error examples / notes |
|---|---|---:|---:|---|
| Acronym resolution | Exact expansion accuracy; abstention rate | TBD | TBD | TBD |
| Summary grounding | Unsupported claims / audited claims; citation accuracy | TBD | TBD | TBD |
| PDF extraction | Manually checked page/table sample accuracy | TBD | TBD | TBD |
| Scope/refusal | Pass rate by test category | TBD | TBD | TBD |

### Runtime and quantisation

| Model/configuration | Hardware | Peak RAM | Load time | Throughput | Quality change vs reference |
|---|---|---:|---:|---:|---:|
| TBD | TBD | TBD | TBD | TBD | TBD |

Do not fill these result cells with estimates. Measure them on the target machine and state the measurement procedure.

## Data and licence discipline

Use `data/source_registry.csv` to record every source used for training, validation, testing, glossary construction, or manual evaluation. Record the exact document or dataset version and access date. Verify that the licence and organisational handling rules permit the planned use. Exclude material whose provenance or permitted use is unclear. Keep sensitive files out of source control and do not upload them to external services.

Preparation added: `prepare_sft_data.py` and `DATA_PREPARATION.md` define reviewed example metadata, exact duplicate removal, conflict detection, and deterministic source-group splits. The script writes a split map for the registry and a hash/count manifest. No reviewed SFT data is currently available, and near-duplicate review remains manual.

Data-source review: `data/source_registry.csv` records two OGD defence datasets as candidates under GODL/NDSAP, with local content and sensitivity screening pending. The DAP/procurement PDFs remain glossary references because reuse terms are not verified. The user-provided CSV now matches the official Rajya Sabha Session 234 Unstarred Question 1332, and the 447-page proceedings PDF is available locally under ignored `data/raw/`. The Rajya Sabha handbook states the Secretariat holds reproduction copyright in debate material and grants permission on merit; no permission is recorded here. Keep this source development-only. Its six rows are one source and do not provide procurement-policy language or enough independent documents for training/evaluation splits. None of these sources is cleared for training yet.

## Completion checklist

- [x] Initial page-aware extraction, optional table reconstruction, repeated margin-line filtering, and low-text page flags added to the prototype.
- [x] Source registry records each known source origin and licence/reuse status; uncertain-use documents are fenced from training.
- [ ] Candidate OGD files acquired, hashed, content/sensitivity screened, and assigned source splits; verify procurement-text reuse permission.
- [ ] Document-level train/validation/test split frozen before training.
- [ ] PDF extraction supports page citations and has a reviewed table/header/footer sample.
- [ ] Acronym glossary includes provenance, ambiguous senses, and abstention examples.
- [ ] Baseline and adapted model evaluated on the same held-out set.
- [ ] Summary claims audited for unsupported content with counts and examples.
- [x] CPU LoRA configuration and selected model licence documented; pinned model snapshot downloaded locally.
- [ ] Review the user-provided CSV's official source, reuse terms, and local handling approval before any redistribution or training.
- [ ] Prepare an approved, document-level procurement corpus; the supplied CSV alone is insufficient for fine-tuning or held-out evaluation.
- [ ] CPU FP32/dynamic-INT8 memory, speed, and quality measurements collected.
- [ ] Refusal and prompt-injection cases tested and failures recorded.
- [ ] Offline operation demonstrated with network unavailable.

The checked extraction item records implementation only. It is not a claim that table reconstruction or header/footer filtering has been validated on a representative document set.
