# Model and public-data selection

## CPU model

Selected starter: **Qwen/Qwen2.5-0.5B-Instruct** at immutable revision `7ae557604adf67be50417f59c2c2f167def9a775`.

- The model card reports 0.49B parameters, 24 layers, a 32,768-token context window, and an instruction-tuned model. The configs record the card's rounded count; `train_lora.py` checks the actual loaded parameter count before training.
- The model repository declares Apache-2.0. Preserve its LICENSE file with the offline snapshot and include attribution/licence notices with any redistributed derivative.
- On CPU, the selected path is FP32 LoRA. Approximate raw FP32 base weights are 1.96 GB from the rounded 0.49B count; this excludes activations, Python, tokenizer, OS, and other processes. It may be slow and requires enough system RAM.
- The shared training and benchmark prompt uses the model tokenizer's chat template when present. The scripts are offline after model and dependencies have been transferred.

Pinned snapshot download, to run only on an approved connected staging machine:

```bash
hf download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --local-dir models/Qwen2.5-0.5B-Instruct-7ae5576
```

The pinned snapshot is now present locally at `models/Qwen2.5-0.5B-Instruct-7ae5576/` (including `model.safetensors`, tokenizer files, config, and `LICENSE`). The directory is gitignored. Retain the LICENSE and verify hashes when transferring the snapshot and wheels to an isolated workstation using the organisation's approved process. One CPU FP32 development inference has run on the supplied CSV; there is no training run or controlled benchmark yet.

## Candidate public sources

The OGD catalogue and site identify the candidate datasets below as NDSAP releases under the Government Open Data License-India. The licence allows reuse/adaptation with attribution, subject to exclusions. Before any training use, acquire and hash the precise local resource, screen its contents for excluded or sensitive material, and retain the attribution and licence record. Registry rows are intentionally marked `candidate` with sensitivity review pending, so the training scripts will refuse to consume them as-is.

| Source | Usefulness | Current status |
|---|---|---|
| [DRDO in Parliament](https://data.gov.in/catalog/drdo-parliament) | Historical public defence Q&A text; may help general defence language and document-grounding examples. It is not a procurement policy corpus. | The catalogue's ZIP control is disabled, and the legacy XLS resource URL returned the OGD homepage HTML on 2026-12-03. No data file was retained; this candidate currently has no working download link. |
| [Defence Production and Export](https://data.gov.in/catalog/defence-production-and-export) | Aggregate production/export figures; potentially useful for grounded numeric extraction examples. | OGD catalogue points to dashboards and does not provide direct downloads for the listed resources. |

The exact procurement PDFs already cited in `data/source_registry.csv` (including DAP 2020 and parliamentary documents) have no verified reuse terms in this project. Use them as terminology references for the prototype only. Do not copy their text into a training or evaluation set unless reuse permission is confirmed.

The user-provided CSV has been matched to the official Rajya Sabha Session 234 Unstarred Question 1332 (10 March 2015); the full proceedings PDF is stored locally under ignored `data/raw/`. It is a parliamentary foreign-investment answer, not a procurement policy corpus. The official Rajya Sabha handbook says copyright for reproducing debate material vests in the Secretariat and permission is granted on merit. No permission record exists in this project, so this source is development-only and is not cleared for training or redistribution.

## Data readiness decision

There is not yet a rights- and content-reviewed procurement-text training corpus in the project. Do not set `source_registry_reviewed` to `true`, do not move candidate rows into a train/validation/test split, and do not report a trained result. The OGD candidates are a defensible first download/review target, but they may not contain enough acquisition-policy language for AoN, GSQR, QR, ToT, or L1. A final task-specific corpus still needs either a confirmed reuse basis for acquisition documents or documents supplied and approved by the organisation.

The synthetic evaluation files are schema/debug examples only; they are not representative training data or a held-out benchmark.
