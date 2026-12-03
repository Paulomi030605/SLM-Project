# Offline CPU LoRA training guide

## What is included

`train_lora.py` fine-tunes a local causal language model with target-only supervised loss. On CPU it supports FP32 LoRA; QLoRA remains an optional CUDA-only path. It checks the recorded and loaded base-model parameter counts against the 3 billion limit. It forces Hugging Face offline environment flags and loads the tokenizer/model with `local_files_only=True`. It writes an adapter, tokenizer, validation loss history, elapsed time, sampled peak host RSS, data/model hashes, source IDs, model revision/licence, and package/device details to a run manifest. CPU runs report GPU memory as unavailable.

The example selects Qwen2.5-0.5B-Instruct at pinned revision `7ae557604adf67be50417f59c2c2f167def9a775`, whose model card reports 0.49B parameters and Apache-2.0. The integer parameter count in the config is the model card's rounded count; before training, the script independently checks the actual loaded parameter count. No model weights or reviewed defence training data are included. The config keeps `source_registry_reviewed: false`, so the script refuses to train until properly permitted, reviewed data and split-specific registry entries exist.

## Data format

Use JSONL with one instruction/response example per line:

```json
{"example_id":"TR-0001","document_id":"DOC-001","source_id":"PUBLIC-DOC-001-EDITION-2024","task":"acronym_expansion","split":"train","instruction":"Expand the marked term using only the passage. If the passage does not resolve it, say that the meaning is unclear.","input":"The acquisition authority recorded AoN before issuing the RFP.","output":"AoN means Acceptance of Necessity in this acquisition context.","evidence_pages":[14],"review_status":"adjudicated"}
```

For summaries, `input` should contain only the source passage(s) and page labels available to the model; `output` should be the reviewed target summary with page citations. Include no fact in a target that is not supported by that source. Keep an example's source document ID and all its chunks in one split.

Training and validation files must use `split` values `train` and `validation` respectively. The script rejects overlap in either `document_id` or `source_id`. It never accepts a test file. Keep the final held-out test set local and separate from all training and configuration files.

Every example must be traceable to `data/source_registry.csv`. Verify the base-model licence, training-data terms, and organisation's handling rules before setting `source_registry_reviewed` to true. Do not train on unreviewed, sensitive, test, or provenance-unclear material.

## Prepare the environment

On an approved connected staging machine, obtain the exact model snapshot and training wheels, record their hashes and licences, and transfer them through the organisation's approved process. For example, using the Hugging Face CLI:

```bash
hf download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --local-dir models/Qwen2.5-0.5B-Instruct-7ae5576
```

Then perform all training on the isolated CPU machine with the transferred files. The training script itself makes no Hub requests. For the CPU path, install a CPU PyTorch build first, then install the remaining packages from the approved local wheelhouse. The FP32 base weights alone need roughly 2 GB; activations, Python, and other processes need additional RAM, so available system memory affects whether training fits and how long it takes. The example caps sequences at 512 tokens and uses micro-batch 1 to limit memory.

The script uses the Transformers `use_cpu` and `eval_strategy` arguments and PEFT LoRA. For CPU LoRA, bitsandbytes is not required. If later enabling CUDA QLoRA, install a compatible bitsandbytes build and review its [installation guide](https://huggingface.co/docs/bitsandbytes/installation), plus the [Transformers Trainer reference](https://huggingface.co/docs/transformers/main_classes/trainer) and [PEFT LoRA reference](https://huggingface.co/docs/peft/main/package_reference/lora). Do not assume that a wheel for another operating system or accelerator will work.

## Configure and run

1. Place the verified model snapshot and tokenizer in the local directory named in the config.
2. Copy `training_config.example.json` to a private local config. Verify the model revision, licence, local snapshot, and loaded parameter count; adjust hyperparameters only on train/validation data.
3. Prepare `data/processed/sft_train.jsonl` and `data/processed/sft_validation.jsonl` using `prepare_sft_data.py` after reviewing every example and source-level permission. Populate/update the source registry with the generated splits and confirm it records data origins/licences.
4. Set `source_registry_reviewed` to `true` only after those checks.
5. Run from the project directory:

```bash
python train_lora.py --config training_config.local.json
```

The CPU defaults are FP32 LoRA, sequence length 512, micro-batch 1, and gradient checkpointing. They are a starting point, not a guarantee that training fits the available RAM or finishes in a useful time. Record any change. Do not select hyperparameters by looking at the final test set.

The shared prompt wrapper and document-assistance policy are defined in `prompt_format.py`; inference must use the same format version. The output includes a small adapter; preserve the exact base model snapshot because the adapter alone is not a complete model. The prompt policy does not guarantee refusal behavior; evaluate it with the separate safety cases.

## What the run manifest does not prove

Validation loss is only a training diagnostic. It does not measure acronym accuracy, summary faithfulness, refusal performance, or unsupported-claim rate. Run the separate human-reviewed evaluation procedures after training. The script records elapsed training time and device details; CPU GPU-memory fields are null. Inference throughput and quantized inference quality belong in the separate runtime comparison.
