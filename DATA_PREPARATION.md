# Training data preparation, provenance, and splits

## Data record

Start with a private reviewed JSONL file. Each row should identify its source document, task, exact input/target, page evidence, and review status:

```json
{"example_id":"EX-0001","document_id":"DOC-001","source_id":"PUBLIC-DOC-001-EDITION-2024","task":"acronym_expansion","instruction":"Expand the marked term using only the passage; abstain if unresolved.","input":"[Page 14] The acquisition authority recorded AoN before issuing the RFP.","output":"AoN means Acceptance of Necessity in this acquisition context. [Page 14]","evidence_pages":[14],"review_status":"adjudicated"}
```

`source_id` must match a specific document edition or dataset version in `data/source_registry.csv`. The registry must record its origin, access date, version, licence/terms, allowed use, and sensitivity review. Do not use sources with unknown provenance or unverified permission. Have a reviewer verify target answers against the cited pages before preparing a training file.

## Preparation script

The standard-library-only `prepare_sft_data.py`:

- validates required fields, source registry presence, permission, sensitivity review, and page evidence;
- normalizes Unicode to NFKC, collapses repeated spaces within lines, and preserves line breaks and table rows in source passages;
- removes exact normalized task/instruction/input/output duplicates;
- stops on identical task/instruction/input records with conflicting targets for human resolution;
- keeps examples from the same source ID or document ID together, and also joins source IDs that share an exact input passage;
- assigns source groups deterministically to train, validation, and test from a seed; and
- writes split JSONL files, `source_split_assignments.csv`, and a manifest with hashes and counts.

Example:

```bash
python prepare_sft_data.py --input data/sft_raw.local.jsonl --registry data/source_registry.csv --output data/processed --seed 42
```

At least three independent source groups are required to make all three splits. The assignment is deterministic but not stratified; inspect task/category counts and group assignments before training. Review near-duplicates manually; the script only detects exact normalized matches and shared exact passages. Do not alter a final test set after evaluating on it.

The script writes split assignments but does not silently edit the source registry. Review `source_split_assignments.csv`, update each matching registry row's `split`, and only then set `source_registry_reviewed` to true in a private training config. `train_lora.py` independently requires non-overlapping train/validation document and source IDs, reviewed registry rows, and train/validation permissions. It never accepts the test file.

The data files and processed outputs may contain sensitive text. They are ignored by Git under the configured local-data patterns. Keep them in an approved local directory and do not send them to external services. The user-provided CSV has been matched to Rajya Sabha Session 234, Unstarred Question 1332, and the official proceedings PDF is saved locally. The Rajya Sabha handbook says copyright for reproducing debate material vests in the Secretariat and permission is granted on merit; this project has no permission record. Keep the CSV and PDF development-only. The CSV has six numbered rows from one small table and is not a suitable train/validation/test corpus; do not turn its rows into separate splits. The repository currently has no reviewed SFT dataset.
