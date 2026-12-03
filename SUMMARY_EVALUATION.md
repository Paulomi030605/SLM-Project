# Summary factuality evaluation

## Purpose and limits

The scorer reports human annotations; it does not decide whether a sentence is true. Text overlap, ROUGE, or an LLM judge alone cannot establish that a claim is supported by a sensitive source document. A final unsupported-claim rate requires page-by-page review of exact system outputs against the original documents.

The current extractive baseline now appends `[Page N]` to each selected source sentence. This helps reviewers trace claims. It does not guarantee that selection preserves surrounding qualifications, negation, table structure, or cross-page context.

## Annotation process

1. Freeze one exact system/configuration and save its output with the source document ID, model/configuration, and run identifier.
2. Split by entire source document before training or tuning. Keep every page and derivative chunk from a document in the same split. Use `development` for rule or prompt changes; reserve `test` for the final frozen system.
3. Break each summary into atomic factual claims. Preserve important qualifiers, dates, quantities, negations, and relationships.
4. Assign `supported` only when cited source pages entail the complete claim; use `unsupported` when the source contradicts the claim or does not provide evidence for it. Use `uncertain` when reviewers cannot decide from the available source/rendering.
5. Record the evidence page(s) and the page citation(s) actually shown in the summary. A citation counts as accurate only if it points to at least one page that supports the claim.
6. Separately list the document's human-selected key facts and link each fact to supported summary claim IDs. This permits an omission estimate; it is not a claim that every useful fact has a single objective reference summary.
7. Have a second reviewer independently check claims and key facts for the final evaluation set. Adjudicate disagreements and keep the original labels and the decision record.

For scanned pages or tables, reviewers should compare the extracted text with the rendered page before labelling. Unreadable or structurally ambiguous evidence should be marked `uncertain`, not treated as supported.

## Metrics

- **Unsupported-claim rate:** unsupported claims / (supported + unsupported claims). Report the numerator, denominator, uncertain count, and audited document count.
- **Answerable-claim omission rate:** supported reference key facts not covered by any supported summary claim / all annotated key facts.
- **Citation coverage:** supported claims with at least one page citation / supported claims.
- **Citation accuracy:** supported claims with a cited page intersecting annotated evidence pages / supported claims that have citations.
- **False cited claim count:** unsupported claims that nevertheless carry one or more page citations.

Report results by document and relevant slices (tables, long documents, quantities/dates, negation, and OCR pages) where sample sizes permit. Include the exact split, sample size, annotation method, uncertainty, and representative errors. Do not combine uncertain claims into the supported denominator.

An exploratory base-model output for the Rajya Sabha Q1332 table is audited locally in `data/raw/RS234_AU1332_model_audit.md`, with the exact output and row/page evidence. Its single development record reports 2 unsupported claims among 9 decided claims, 1 uncertain claim, and 0/7 citation coverage. This is a failure analysis for one output, not a held-out or representative performance estimate. The record and proceedings text remain in ignored `data/raw/` because reproduction permission is not on file.

## Input and scorer

Each JSONL record in `data/summary_eval_template.jsonl` represents one exact system output for one document. Keep local paths for sensitive PDFs in the local evaluation file only. `source_id` must identify a specific document edition or dataset version, not a broad publisher. `covered_by_claim_ids` counts as covered only when the linked claim is labelled supported.

Run the manually annotated records with:

```bash
python evaluate_summaries.py --input data/summary_eval_dev.jsonl
```

`data/summary_eval_dev.jsonl` is a self-authored synthetic schema example, not a measurement of the app and not a held-out test set. Replace or extend it with reviewed document-level data before reporting model performance. Record real source provenance and licence terms in `data/source_registry.csv`.
