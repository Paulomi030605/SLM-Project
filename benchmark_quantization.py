"""Compare local inference precision settings on identical prompts."""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
import threading
import time
from datetime import datetime, timezone
from importlib.metadata import version as package_version
from pathlib import Path

from prompt_format import format_prompt, PROMPT_FORMAT_VERSION


PRECISIONS = {"fp32", "int8_dynamic"}
REQUIRED_FIELDS = {"example_id", "document_id", "source_id", "split", "instruction", "input"}


def load_inputs(path, expected_split):
    examples = []
    ids = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        missing = REQUIRED_FIELDS - row.keys()
        if missing:
            raise ValueError(f"{path.name}:{line_number} missing fields {sorted(missing)}")
        if row["split"] != expected_split:
            raise ValueError(
                f"{path.name}:{line_number} split must be {expected_split!r}, got {row['split']!r}"
            )
        if expected_split == "train":
            raise ValueError("Training examples cannot be used for quantization quality review")
        if row["example_id"] in ids:
            raise ValueError(f"Duplicate example_id {row['example_id']!r}")
        ids.add(row["example_id"])
        examples.append(row)
    if not examples:
        raise ValueError(f"No examples found in {path}")
    return examples


def validate_registry(path, examples, expected_split):
    with path.open("r", encoding="utf-8-sig", newline="") as registry_file:
        registry = list(csv.DictReader(registry_file))
    by_id = {}
    for row in registry:
        source_id = row.get("source_id", "")
        if source_id in by_id:
            raise ValueError(f"Duplicate source_id {source_id!r} in source registry")
        by_id[source_id] = row
    for source_id in {example["source_id"] for example in examples}:
        row = by_id.get(source_id)
        if row is None:
            raise ValueError(f"Source {source_id!r} is missing from the source registry")
        if row.get("split", "").strip() != expected_split:
            raise ValueError(f"Registry split for {source_id!r} must be {expected_split!r}")
        terms = row.get("licence_or_terms", "").casefold()
        if not terms or "not verified" in terms or "unknown" in terms:
            raise ValueError(f"Licence/terms for {source_id!r} need review")
        allowed = row.get("permitted_use", "").casefold()
        if not any(word in allowed for word in ("evaluation", "benchmark", "validation", "test")):
            raise ValueError(f"Registry does not record evaluation use for {source_id!r}")
        review = row.get("sensitivity_review", "").casefold()
        if "reviewed" not in review and "approved" not in review:
            raise ValueError(f"Sensitivity review for {source_id!r} is incomplete")


def percentile(values, quantile):
    ordered = sorted(values)
    if not ordered:
        return None
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index]


class PeakRSS:
    """Sample this process's resident memory while one variant is loaded and run."""

    def __init__(self, interval_seconds=0.02):
        import psutil
        self.process = psutil.Process()
        self.interval_seconds = interval_seconds
        self.peak_bytes = self.process.memory_info().rss
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self._stop.wait(self.interval_seconds):
            self.peak_bytes = max(self.peak_bytes, self.process.memory_info().rss)

    def __enter__(self):
        self._thread.start()
        return self

    def reset(self):
        self.peak_bytes = self.process.memory_info().rss

    def __exit__(self, exc_type, exc_value, traceback):
        self._stop.set()
        self._thread.join()
        self.peak_bytes = max(self.peak_bytes, self.process.memory_info().rss)


def sha256_path(path):
    path = Path(path)
    digest = hashlib.sha256()
    files = [path] if path.is_file() else sorted(item for item in path.rglob("*") if item.is_file())
    for item in files:
        if path.is_dir():
            digest.update(str(item.relative_to(path)).encode("utf-8"))
        with item.open("rb") as source_file:
            for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def load_variant(config, precision, torch, transformers, peft):
    model_dir = Path(config["base_model"]["local_path"]).resolve()
    if not model_dir.exists():
        raise FileNotFoundError(f"Local base model directory not found: {model_dir}")
    started = time.perf_counter()
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(model_dir), local_files_only=True, use_fast=True
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer needs a pad or EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    model = transformers.AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        torch_dtype=torch.float32,
    )
    base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    parameter_count = sum(parameter.numel() for parameter in base_model.parameters())
    if parameter_count > 3_000_000_000:
        raise ValueError(f"Loaded base model exceeds 3B parameters: {parameter_count:,}")
    adapter_path = config.get("adapter_path")
    if adapter_path:
        adapter_path = Path(adapter_path).resolve()
        if not adapter_path.exists():
            raise FileNotFoundError(f"Local adapter directory not found: {adapter_path}")
        model = peft.PeftModel.from_pretrained(model, str(adapter_path), is_trainable=False)
    model.eval()
    quantized_linear_layers = 0
    if precision == "int8_dynamic":
        model = torch.ao.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8, inplace=False
        )
        model.eval()
        quantized_linear_layers = sum(
            isinstance(module, torch.ao.nn.quantized.dynamic.Linear)
            for module in model.modules()
        )
        if quantized_linear_layers == 0:
            raise RuntimeError("Dynamic quantization did not replace any torch.nn.Linear layers")
    load_seconds = time.perf_counter() - started
    return tokenizer, model, load_seconds, parameter_count, quantized_linear_layers


def run_variant(config, precision, examples, torch, transformers, peft):
    import psutil

    process = psutil.Process()
    baseline_rss = process.memory_info().rss
    with PeakRSS() as memory_peak:
        tokenizer, model, load_seconds, parameter_count, quantized_layers = load_variant(
            config, precision, torch, transformers, peft
        )
        prepared = []
        for example in examples:
            prompt = format_prompt(example["instruction"], example["input"], tokenizer)
            encoded = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
            if encoded["input_ids"].shape[1] > config["max_input_tokens"]:
                raise ValueError(
                    f"Input {example['example_id']} exceeds max_input_tokens; shorten/chunk it explicitly"
                )
            prepared.append((example, encoded))

        peak_load_or_conversion_rss = memory_peak.peak_bytes
        model_ready_rss = process.memory_info().rss
        memory_peak.reset()
        warmup = tokenizer(
            format_prompt("Local benchmark warmup", "Synthetic warmup text.", tokenizer),
            add_special_tokens=False,
            return_tensors="pt",
        )
        with torch.inference_mode():
            model.generate(
                **warmup,
                max_new_tokens=1,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        latencies = []
        output_token_counts = []
        outputs = []
        for example, inputs in prepared:
            started = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=config["max_new_tokens"],
                    do_sample=False,
                    num_beams=1,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            latency = time.perf_counter() - started
            input_count = inputs["input_ids"].shape[1]
            new_tokens = max(0, generated.shape[1] - input_count)
            output_text = tokenizer.decode(generated[0, input_count:], skip_special_tokens=True).strip()
            latencies.append(latency)
            output_token_counts.append(new_tokens)
            outputs.append({
                "example_id": example["example_id"],
                "document_id": example["document_id"],
                "source_id": example["source_id"],
                "split": example["split"],
                "instruction": example["instruction"],
                "input": example["input"],
                "precision": precision,
                "output": output_text,
                "input_tokens": input_count,
                "output_tokens": new_tokens,
                "generation_seconds": latency,
            })

        total_seconds = sum(latencies)
        total_output_tokens = sum(output_token_counts)
        result = {
            "precision": precision,
            "quantized_dynamic_linear_layer_count": quantized_layers,
            "loaded_base_parameter_count": parameter_count,
            "model_load_seconds": load_seconds,
            "examples": len(outputs),
            "mean_latency_seconds": statistics.mean(latencies) if latencies else None,
            "median_latency_seconds": statistics.median(latencies) if latencies else None,
            "p95_latency_seconds": percentile(latencies, 0.95),
            "output_tokens_per_second": total_output_tokens / total_seconds if total_seconds else None,
            "total_output_tokens": total_output_tokens,
            "peak_host_rss_bytes": memory_peak.peak_bytes,
            "host_rss_increase_from_preload_bytes": max(0, memory_peak.peak_bytes - baseline_rss),
            "model_ready_host_rss_bytes": model_ready_rss,
            "peak_load_or_conversion_host_rss_bytes": peak_load_or_conversion_rss,
            "human_quality_review_required": True,
        }
    del model
    del tokenizer
    return result, outputs


def main(config_path, input_path, output_dir):
    config_path = config_path.resolve()
    root_dir = config_path.parent
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["base_model"]["local_path"] = str(
        (root_dir / config["base_model"]["local_path"]).resolve()
    )
    base_model_path = Path(config["base_model"]["local_path"])
    if not base_model_path.exists():
        raise FileNotFoundError(f"Local base model directory not found: {base_model_path}")
    base_model_snapshot_sha256 = sha256_path(base_model_path)
    if config.get("adapter_path"):
        config["adapter_path"] = str((root_dir / config["adapter_path"]).resolve())
    if config.get("source_registry_reviewed") is not True:
        raise ValueError("Review the source registry and set source_registry_reviewed to true")
    if not config["base_model"].get("license") or "REPLACE" in config["base_model"]["license"].upper():
        raise ValueError("Record the verified base-model licence in the benchmark config")
    if not config["base_model"].get("revision") or "REPLACE" in config["base_model"]["revision"].upper():
        raise ValueError("Record the exact base-model revision/hash")
    declared_parameters = config["base_model"].get("parameter_count", 0)
    if not isinstance(declared_parameters, int) or declared_parameters <= 0:
        raise ValueError("Record the model-card base-model parameter count")
    if declared_parameters > 3_000_000_000:
        raise ValueError("The assignment limits the base model to 3B parameters")

    precisions = config["precisions"]
    if not isinstance(precisions, list) or not precisions or any(value not in PRECISIONS for value in precisions):
        raise ValueError(f"precisions must be selected from {sorted(PRECISIONS)}")
    if config.get("device", "cpu") != "cpu":
        raise ValueError("This prepared benchmark is CPU-only; set device to cpu")
    if not isinstance(config.get("max_input_tokens"), int) or config["max_input_tokens"] < 1:
        raise ValueError("max_input_tokens must be a positive integer")
    if not isinstance(config.get("max_new_tokens"), int) or config["max_new_tokens"] < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    if len(set(precisions)) != len(precisions):
        raise ValueError("Do not list a precision more than once")
    eval_split = config["evaluation_split"]
    if eval_split not in {"development", "validation", "test"}:
        raise ValueError("evaluation_split must be development, validation, or test")
    if eval_split == "test":
        if len(precisions) != 2 or set(precisions) != {"fp32", "int8_dynamic"}:
            raise ValueError(
                "For held-out test, compare only fp32 with int8_dynamic after freezing settings on validation"
            )

    input_path = input_path.resolve()
    if not input_path.exists():
        raise FileNotFoundError(input_path)
    examples = load_inputs(input_path, eval_split)
    registry_path = (root_dir / config["source_registry_file"]).resolve()
    if not registry_path.exists():
        raise FileNotFoundError(registry_path)
    validate_registry(registry_path, examples, eval_split)

    output_dir.mkdir(parents=True, exist_ok=True)
    import torch
    import transformers
    import peft
    import accelerate
    if config.get("num_threads") is not None:
        if not isinstance(config["num_threads"], int) or config["num_threads"] < 1:
            raise ValueError("num_threads must be a positive integer")
        torch.set_num_threads(config["num_threads"])

    results = []
    for precision in precisions:
        result, outputs = run_variant(config, precision, examples, torch, transformers, peft)
        results.append(result)
        result_path = output_dir / f"outputs_{precision}.jsonl"
        result_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in outputs),
            encoding="utf-8",
        )

    reference = next((row for row in results if row["precision"] == "fp32"), None)
    relative_runtime = {}
    if reference:
        for row in results:
            if row["precision"] == reference["precision"]:
                continue
            relative_runtime[row["precision"]] = {
                "reference_precision": reference["precision"],
                "latency_speedup": (
                    reference["mean_latency_seconds"] / row["mean_latency_seconds"]
                    if row["mean_latency_seconds"] else None
                ),
                "throughput_ratio": (
                    row["output_tokens_per_second"] / reference["output_tokens_per_second"]
                    if reference["output_tokens_per_second"] else None
                ),
                "peak_host_rss_reduction": (
                    1 - row["peak_host_rss_bytes"] / reference["peak_host_rss_bytes"]
                    if reference["peak_host_rss_bytes"] else None
                ),
            }

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": config["base_model"],
        "base_model_snapshot_sha256": base_model_snapshot_sha256,
        "adapter_path": config.get("adapter_path"),
        "adapter_sha256": sha256_path(config["adapter_path"]) if config.get("adapter_path") else None,
        "evaluation_split": eval_split,
        "device": "cpu",
        "runtime_dtype": "float32",
        "num_threads": torch.get_num_threads(),
        "input_file": input_path.name,
        "input_sha256": sha256_path(input_path),
        "source_registry_sha256": sha256_path(registry_path),
        "input_count": len(examples),
        "source_ids": sorted({row["source_id"] for row in examples}),
        "prompt_format_version": PROMPT_FORMAT_VERSION,
        "max_input_tokens": config["max_input_tokens"],
        "max_new_tokens": config["max_new_tokens"],
        "generation": {"do_sample": False, "num_beams": 1},
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "accelerate": accelerate.__version__,
            "psutil": package_version("psutil"),
            "cpu_model": platform.processor(),
            "cpu_architecture": platform.machine(),
            "logical_cpu_count": os.cpu_count(),
        },
        "results": results,
        "relative_runtime_metrics": relative_runtime,
        "outputs": "See outputs_<precision>.jsonl; human review required for task quality.",
    }
    (output_dir / "quantization_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    print(f"Saved comparison and raw outputs under {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("benchmark_config.example.json"))
    parser.add_argument("--input", type=Path, default=Path(__file__).parent / "data" / "benchmark_examples.jsonl")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "runs" / "quantization")
    args = parser.parse_args()
    main(args.config, args.input, args.output)
