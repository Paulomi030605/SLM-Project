# CPU quantisation and inference benchmark

## What it compares

`benchmark_quantization.py` compares the same local model, optional LoRA adapter, prompts, and deterministic generation settings in FP32 and PyTorch dynamic INT8. Dynamic INT8 replaces supported `torch.nn.Linear` modules with dynamic quantized linear modules; embeddings and other unsupported layers remain in FP32. It records model load time, generation latency, output tokens/second, sampled peak process RSS, CPU details, model revision/licence, source IDs, and hashes of inputs, source registry, and adapter.

This is an implementation of one CPU INT8 route, not a claim that every layer is quantized. The bundled example uses the official PyTorch `torch.ao.quantization.quantize_dynamic` API. The conversion may not support every architecture or adapter combination; the script stops if it converts no linear layers. Verify generated outputs manually. There is no CPU 4-bit path in this scaffold.

## Data and split rules

Use the same labelled non-training examples for every variant. Prefer `development` or `validation` while selecting settings. For `test`, the script permits only FP32 and dynamic INT8 after settings are frozen. Register each source with its exact version, licence/terms, evaluation permission, and completed sensitivity review. Keep the held-out set out of training files.

Input JSONL has one row per case:

```json
{"example_id":"EV-0001","document_id":"DOC-001","source_id":"PUBLIC-DOC-001-EDITION-2024","split":"development","instruction":"Answer using only the supplied text; cite the page.","input":"[Page 2] AoN was accorded before issue of the RFP."}
```

Use the same exact file and chat template for every run. The benchmark refuses inputs over `max_input_tokens`; chunk them explicitly and keep each source document in one split. The prompt wrapper includes a document-assistance and untrusted-document policy; this does not prove refusal behavior, which requires the separate human-reviewed safety evaluation.

## Configure and run

1. Place the same verified local model snapshot and optional adapter on disk for each run.
2. Copy `benchmark_config.example.json` to a private config. Verify the revision, model licence, parameter count, and reviewed evaluation source.
3. Prepare the development or validation JSONL; set the registry split to match.
4. On the final test set, list only `fp32` and `int8_dynamic` after freezing all settings.
5. Run locally:

```bash
python benchmark_quantization.py --config benchmark_config.local.json --input data/benchmark_examples.jsonl --output runs/quantization
```

`requirements-train.txt` includes `psutil` for sampled process RSS. Install dependencies from the approved offline wheel bundle; the benchmark makes no Hub requests.

## Measurement interpretation

- Generation latency excludes prompt tokenization and includes deterministic generation only. The fixed synthetic warm-up is excluded from recorded cases.
- Throughput is generated tokens divided by generation time across the listed cases. Keep CPU, thread count, task mix, input lengths, and output limit fixed.
- RSS is process resident memory sampled every 20 ms. The report includes memory after the model is ready, peak RSS during load/conversion, and sampled peak RSS during generation. Brief peaks between samples can be missed; report these as sampled process RSS, not exact peak system RAM.
- Compare quantized outputs against FP32 with human-adjudicated task labels. The script does not infer factuality from string similarity, validation loss, or another model.
- The relative report includes latency, throughput, and sampled host-memory ratios against FP32. It does not compute a quality score.
- Output files may contain source text. Keep `runs/` protected and do not commit or upload the outputs.
- No model runs or benchmark measurements have been collected yet.
