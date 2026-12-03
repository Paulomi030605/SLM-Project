"""Offline LoRA/QLoRA supervised fine-tuning scaffold for a local causal LM."""

import os

# Set before importing Transformers so accidental Hub fallback stays disabled.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import argparse
import csv
import hashlib
from importlib.metadata import version as package_version
import json
import platform
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from prompt_format import format_prompt, PROMPT_FORMAT_VERSION


MAX_BASE_MODEL_PARAMETERS = 3_000_000_000
REQUIRED_EXAMPLE_FIELDS = {
    "example_id", "document_id", "source_id", "task", "split",
    "instruction", "input", "output", "evidence_pages", "review_status",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as data_file:
        for chunk in iter(lambda: data_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_directory(path):
    digest = hashlib.sha256()
    for item in sorted(entry for entry in path.rglob("*") if entry.is_file()):
        digest.update(str(item.relative_to(path)).encode("utf-8"))
        with item.open("rb") as source_file:
            for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


class PeakRSS:
    """Sample this process's resident memory during training and evaluation."""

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

    def __exit__(self, exc_type, exc_value, traceback):
        self._stop.set()
        self._thread.join()
        self.peak_bytes = max(self.peak_bytes, self.process.memory_info().rss)


def read_jsonl(path, expected_split):
    examples = []
    ids = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        example = json.loads(line)
        missing = REQUIRED_EXAMPLE_FIELDS - example.keys()
        if missing:
            raise ValueError(f"{path.name}:{line_number} missing fields: {sorted(missing)}")
        if example["split"] != expected_split:
            raise ValueError(
                f"{path.name}:{line_number} has split={example['split']!r}; "
                f"expected {expected_split!r}"
            )
        if example["example_id"] in ids:
            raise ValueError(f"Duplicate example_id {example['example_id']!r} in {path.name}")
        if not all(isinstance(example[field], str) and example[field].strip()
                   for field in ("task", "instruction", "input", "output")):
            raise ValueError(f"{path.name}:{line_number} task/instruction/input/output must be non-empty strings")
        if example["review_status"] not in {"reviewed", "adjudicated"}:
            raise ValueError(f"{path.name}:{line_number} example is not reviewed")
        if not isinstance(example["evidence_pages"], list) or not example["evidence_pages"]:
            raise ValueError(f"{path.name}:{line_number} needs evidence_pages")
        if any(not isinstance(page, int) or page < 1 for page in example["evidence_pages"]):
            raise ValueError(f"{path.name}:{line_number} has invalid evidence_pages")
        if not example["document_id"].strip() or not example["source_id"].strip():
            raise ValueError(f"{path.name}:{line_number} document_id/source_id must not be empty")
        if not example["output"].strip():
            raise ValueError(f"{path.name}:{line_number} output must not be empty")
        ids.add(example["example_id"])
        examples.append(example)
    if not examples:
        raise ValueError(f"No examples found in {path}")
    return examples


def validate_separation(train_examples, validation_examples):
    for field in ("document_id", "source_id"):
        train_values = {row[field] for row in train_examples}
        validation_values = {row[field] for row in validation_examples}
        overlap = train_values & validation_values
        if overlap:
            raise ValueError(
                f"Train/validation leakage: {field} appears in both splits: "
                f"{sorted(overlap)[:5]}"
            )


def validate_registry(registry_path, train_examples, validation_examples):
    with registry_path.open("r", encoding="utf-8-sig", newline="") as registry_file:
        rows = list(csv.DictReader(registry_file))
    registry = {}
    for row in rows:
        source_id = row.get("source_id", "")
        if source_id in registry:
            raise ValueError(f"Duplicate source_id {source_id!r} in source registry")
        registry[source_id] = row
    for expected_split, examples in (("train", train_examples),
                                     ("validation", validation_examples)):
        for source_id in {row["source_id"] for row in examples}:
            row = registry.get(source_id)
            if row is None:
                raise ValueError(f"Source {source_id!r} is missing from the source registry")
            if row.get("split", "").strip() != expected_split:
                raise ValueError(
                    f"Registry split for {source_id!r} must be {expected_split!r}"
                )
            terms = row.get("licence_or_terms", "").casefold()
            if not terms or "not verified" in terms or "unknown" in terms:
                raise ValueError(f"Licence/terms for {source_id!r} need review")
            permitted_use = row.get("permitted_use", "").casefold()
            allowed_uses = ("train", "training", "fine-tun")
            if expected_split == "validation":
                allowed_uses += ("validation", "evaluation", "eval")
            if not any(word in permitted_use for word in allowed_uses):
                raise ValueError(f"Registry does not record training use for {source_id!r}")
            sensitivity = row.get("sensitivity_review", "").casefold()
            if "reviewed" not in sensitivity and "approved" not in sensitivity:
                raise ValueError(f"Sensitivity review for {source_id!r} is incomplete")


def validate_config(config):
    model = config.get("base_model", {})
    count = model.get("parameter_count")
    if not isinstance(count, int) or count < 1 or count > MAX_BASE_MODEL_PARAMETERS:
        raise ValueError("base_model.parameter_count must be a positive model-card count no greater than 3B")
    if not model.get("model_id") or "REPLACE" in str(model["model_id"]).upper():
        raise ValueError("Set base_model.model_id to the exact model name")
    if not model.get("revision") or "REPLACE" in str(model["revision"]).upper():
        raise ValueError("Set base_model.revision to the exact local model revision/hash")
    if not model.get("license") or "REPLACE" in str(model["license"]).upper():
        raise ValueError("Record the verified model licence in base_model.license")
    if config.get("source_registry_reviewed") is not True:
        raise ValueError("Review and populate data/source_registry.csv before training")
    if config.get("quantization") not in {"qlora_4bit", "lora"}:
        raise ValueError("quantization must be qlora_4bit or lora")
    device = config.get("device", "cuda")
    if device not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda")
    if device == "cpu":
        if config["quantization"] != "lora":
            raise ValueError("CPU training supports unquantized LoRA only; QLoRA requires CUDA")
        if config.get("compute_dtype") != "float32":
            raise ValueError("CPU LoRA requires compute_dtype=float32")
    elif config.get("compute_dtype") not in {"float16", "bfloat16"}:
        raise ValueError("CUDA compute_dtype must be float16 or bfloat16")


class SupervisedDataset:
    """Tokenize prompt and target separately; loss is applied to target only."""

    def __init__(self, examples, tokenizer, max_length):
        self.rows = []
        self.truncated_prompts = 0
        for example in examples:
            prompt_ids = tokenizer(
                format_prompt(example["instruction"], example["input"], tokenizer),
                add_special_tokens=False, truncation=False
            )["input_ids"]
            target_ids = tokenizer(
                example["output"].strip(), add_special_tokens=False, truncation=False
            )["input_ids"]
            if tokenizer.eos_token_id is not None:
                target_ids = target_ids + [tokenizer.eos_token_id]
            if len(target_ids) >= max_length:
                raise ValueError(
                    f"Target in {example['example_id']} is >= max_seq_length; shorten it explicitly"
                )
            prompt_budget = max_length - len(target_ids)
            if len(prompt_ids) > prompt_budget:
                prompt_ids = prompt_ids[-prompt_budget:]
                self.truncated_prompts += 1
            input_ids = prompt_ids + target_ids
            labels = ([-100] * len(prompt_ids)) + target_ids
            self.rows.append({"input_ids": input_ids, "labels": labels})

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def make_collator(tokenizer, torch):
    def collate(rows):
        max_length = max(len(row["input_ids"]) for row in rows)
        input_ids, labels, attention_mask = [], [], []
        for row in rows:
            padding = max_length - len(row["input_ids"])
            input_ids.append(row["input_ids"] + [tokenizer.pad_token_id] * padding)
            labels.append(row["labels"] + [-100] * padding)
            attention_mask.append([1] * len(row["input_ids"]) + [0] * padding)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }
    return collate


def main(config_path):
    config_path = config_path.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    validate_config(config)

    base_dir = config_path.parent
    resolve = lambda value: (base_dir / value).resolve()
    model_path = resolve(config["base_model"]["local_path"])
    train_path = resolve(config["train_file"])
    validation_path = resolve(config["validation_file"])
    registry_path = resolve(config["source_registry_file"])
    output_dir = resolve(config["output_dir"])
    for path, label in ((model_path, "local base model"), (train_path, "train file"),
                        (validation_path, "validation file"), (registry_path, "source registry")):
        if not path.exists():
            raise FileNotFoundError(f"{label} not found: {path}")

    train_examples = read_jsonl(train_path, "train")
    validation_examples = read_jsonl(validation_path, "validation")
    validate_separation(train_examples, validation_examples)
    validate_registry(registry_path, train_examples, validation_examples)

    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    device = config.get("device", "cuda")
    use_cuda = device == "cuda"
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError("device=cuda was selected, but no CUDA GPU was detected.")
    if use_cuda and torch.cuda.device_count() != 1:
        raise RuntimeError("This scaffold currently expects exactly one visible CUDA GPU.")
    dtype = getattr(torch, config["compute_dtype"])
    if use_cuda and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected GPU does not report bfloat16 support; choose float16.")

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path), local_files_only=True, use_fast=True
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer needs a pad or EOS token")
        tokenizer.pad_token = tokenizer.eos_token

    quantized = config["quantization"] == "qlora_4bit"
    quantization_config = None
    if quantized:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )

    model_load_args = {
        "local_files_only": True,
        "torch_dtype": dtype,
    }
    if quantization_config is not None:
        model_load_args["quantization_config"] = quantization_config
    if use_cuda:
        model_load_args["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(str(model_path), **model_load_args)
    actual_parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if actual_parameter_count > MAX_BASE_MODEL_PARAMETERS:
        raise ValueError(
            f"Loaded base model has {actual_parameter_count:,} parameters, above the 3B limit"
        )
    model.config.use_cache = False
    if quantized:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=config["gradient_checkpointing"]
        )
    if config["gradient_checkpointing"] and not quantized:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    target_modules = config["lora"]["target_modules"]
    if isinstance(target_modules, list) and not target_modules:
        raise ValueError("lora.target_modules must not be an empty list")
    lora_config = LoraConfig(
        r=config["lora"]["rank"],
        lora_alpha=config["lora"]["alpha"],
        lora_dropout=config["lora"]["dropout"],
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    max_length = config["max_seq_length"]
    train_dataset = SupervisedDataset(train_examples, tokenizer, max_length)
    validation_dataset = SupervisedDataset(validation_examples, tokenizer, max_length)
    output_dir.mkdir(parents=True, exist_ok=True)
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=config["num_train_epochs"],
        per_device_train_batch_size=config["per_device_train_batch_size"],
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=config["learning_rate"],
        logging_strategy="steps",
        logging_steps=config["logging_steps"],
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=dtype == torch.float16,
        bf16=dtype == torch.bfloat16,
        use_cpu=not use_cuda,
        gradient_checkpointing=config["gradient_checkpointing"],
        report_to="none",
        remove_unused_columns=False,
        seed=config["seed"],
        data_seed=config["seed"],
        save_total_limit=2,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=make_collator(tokenizer, torch),
    )

    import psutil
    baseline_rss = psutil.Process().memory_info().rss
    started = time.perf_counter()
    with PeakRSS() as memory_peak:
        trainer.train()
        elapsed = time.perf_counter() - started
        eval_metrics = trainer.evaluate()
        trainer.save_model(str(output_dir / "adapter"))
        tokenizer.save_pretrained(str(output_dir / "adapter"))

    import accelerate
    import peft
    import transformers

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": {
            "model_id": config["base_model"]["model_id"],
            "revision": config["base_model"]["revision"],
            "parameter_count": config["base_model"]["parameter_count"],
            "loaded_parameter_count": actual_parameter_count,
            "license": config["base_model"]["license"],
            "local_snapshot_path": str(model_path),
            "local_snapshot_sha256": sha256_directory(model_path),
        },
        "quantization": config["quantization"],
        "prompt_format_version": PROMPT_FORMAT_VERSION,
        "compute_dtype": config["compute_dtype"],
        "lora": config["lora"],
        "training_config": config,
        "data": {
            "train_file": train_path.name,
            "train_sha256": sha256_file(train_path),
            "validation_file": validation_path.name,
            "validation_sha256": sha256_file(validation_path),
            "source_registry_file": registry_path.name,
            "source_registry_sha256": sha256_file(registry_path),
            "train_example_count": len(train_examples),
            "validation_example_count": len(validation_examples),
            "train_task_counts": {
                task: sum(row["task"] == task for row in train_examples)
                for task in sorted({row["task"] for row in train_examples})
            },
            "validation_task_counts": {
                task: sum(row["task"] == task for row in validation_examples)
                for task in sorted({row["task"] for row in validation_examples})
            },
            "train_source_ids": sorted({row["source_id"] for row in train_examples}),
            "validation_source_ids": sorted({row["source_id"] for row in validation_examples}),
            "prompt_truncations_train": train_dataset.truncated_prompts,
            "prompt_truncations_validation": validation_dataset.truncated_prompts,
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "accelerate": accelerate.__version__,
            "bitsandbytes": package_version("bitsandbytes") if quantized else None,
            "device": device,
            "gpu": torch.cuda.get_device_name(0) if use_cuda else None,
        },
        "measurements": {
            "training_seconds": elapsed,
            "peak_host_rss_bytes": memory_peak.peak_bytes,
            "host_rss_increase_from_preload_bytes": max(0, memory_peak.peak_bytes - baseline_rss),
            "peak_gpu_memory_allocated_bytes": torch.cuda.max_memory_allocated() if use_cuda else None,
            "peak_gpu_memory_reserved_bytes": torch.cuda.max_memory_reserved() if use_cuda else None,
            "validation_metrics": eval_metrics,
            "trainer_log_history": trainer.state.log_history,
        },
        "network_used_by_script": False,
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    print(f"Saved adapter and run manifest under {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("training_config.example.json"))
    main(parser.parse_args().config)
