"""Clean, exact-deduplicate, and split reviewed SFT JSONL by source group."""

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path


REQUIRED_FIELDS = {
    "example_id", "document_id", "source_id", "task", "instruction", "input",
    "output", "evidence_pages", "review_status",
}
ALLOWED_REVIEW = {"reviewed", "adjudicated"}


def normalize_text(value):
    value = unicodedata.normalize("NFKC", value)
    return re.sub(r"\s+", " ", value).strip()


def normalize_context(value):
    value = unicodedata.normalize("NFKC", value)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in value.splitlines()]
    normalized = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", normalized).strip()


def load_registry(path):
    with path.open("r", encoding="utf-8-sig", newline="") as source_file:
        rows = list(csv.DictReader(source_file))
    registry = {}
    for row in rows:
        source_id = row.get("source_id", "")
        if not source_id or source_id in registry:
            raise ValueError(f"Empty or duplicate source_id in registry: {source_id!r}")
        registry[source_id] = row
    return registry


def load_examples(path, registry):
    examples = []
    seen_ids = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        missing = REQUIRED_FIELDS - row.keys()
        if missing:
            raise ValueError(f"{path.name}:{line_number} missing fields {sorted(missing)}")
        if row["example_id"] in seen_ids:
            raise ValueError(f"Duplicate example_id {row['example_id']!r}")
        seen_ids.add(row["example_id"])
        if row["review_status"] not in ALLOWED_REVIEW:
            raise ValueError(f"{row['example_id']}: only reviewed/adjudicated examples are allowed")
        if not all(isinstance(row[key], str) and row[key].strip()
                   for key in ("document_id", "source_id", "task", "instruction", "input", "output")):
            raise ValueError(f"{row['example_id']}: required text and ID fields must be non-empty")
        if not isinstance(row["evidence_pages"], list) or not row["evidence_pages"]:
            raise ValueError(f"{row['example_id']}: evidence_pages must be a non-empty list")
        if any(not isinstance(page, int) or page < 1 for page in row["evidence_pages"]):
            raise ValueError(f"{row['example_id']}: evidence_pages must contain positive integers")

        source = registry.get(row["source_id"])
        if source is None:
            raise ValueError(f"{row['example_id']}: source_id missing from source registry")
        terms = source.get("licence_or_terms", "").casefold()
        if not terms or "not verified" in terms or "unknown" in terms:
            raise ValueError(f"{row['source_id']}: licence/terms need review")
        review = source.get("sensitivity_review", "").casefold()
        if "reviewed" not in review and "approved" not in review:
            raise ValueError(f"{row['source_id']}: sensitivity review is incomplete")

        cleaned = dict(row)
        for key in ("task", "instruction", "output"):
            cleaned[key] = normalize_text(row[key])
        cleaned["input"] = normalize_context(row["input"])
        cleaned["evidence_pages"] = sorted(set(row["evidence_pages"]))
        examples.append(cleaned)
    if not examples:
        raise ValueError("No reviewed examples were found")
    return examples


def validate_split_permissions(registry, assignment):
    for source_id, split in assignment.items():
        permitted = registry[source_id].get("permitted_use", "").casefold()
        if split == "train":
            allowed = ("train", "training", "fine-tun")
        else:
            allowed = ("evaluation", "validation", "test")
        if not any(word in permitted for word in allowed):
            raise ValueError(
                f"Registry does not permit {split} use for {source_id!r}"
            )


def deduplicate(examples):
    examples = sorted(
        examples,
        key=lambda row: (row["source_id"], row["document_id"], row["example_id"]),
    )
    targets_by_input = defaultdict(set)
    for row in examples:
        key = (row["task"], row["instruction"], row["input"])
        targets_by_input[key].add(row["output"])
    conflicts = [key for key, outputs in targets_by_input.items() if len(outputs) > 1]
    if conflicts:
        raise ValueError(
            f"Found {len(conflicts)} identical task/instruction/input items with conflicting "
            "targets. Review and resolve them before splitting."
        )

    unique = []
    seen = set()
    for row in examples:
        key = (
            row["task"], row["instruction"], row["input"], row["output"],
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique, len(examples) - len(unique)


class UnionFind:
    def __init__(self, values):
        self.parent = {value: value for value in values}

    def find(self, value):
        if self.parent[value] != value:
            self.parent[value] = self.find(self.parent[value])
        return self.parent[value]

    def union(self, left, right):
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[max(left_root, right_root)] = min(left_root, right_root)


def source_groups(examples):
    sources = {row["source_id"] for row in examples}
    union_find = UnionFind(sources)
    shared_inputs = defaultdict(set)
    shared_documents = defaultdict(set)
    for row in examples:
        shared_inputs[row["input"]].add(row["source_id"])
        shared_documents[row["document_id"]].add(row["source_id"])
    for values in (*shared_inputs.values(), *shared_documents.values()):
        values = sorted(values)
        for source_id in values[1:]:
            union_find.union(values[0], source_id)
    groups = defaultdict(list)
    for source_id in sorted(sources):
        groups[union_find.find(source_id)].append(source_id)
    return list(groups.values())


def make_splits(groups, seed, validation_fraction, test_fraction):
    if not 0 < validation_fraction < 1 or not 0 < test_fraction < 1:
        raise ValueError("validation_fraction and test_fraction must be between 0 and 1")
    if validation_fraction + test_fraction >= 1:
        raise ValueError("validation_fraction + test_fraction must be less than 1")
    if len(groups) < 3:
        raise ValueError(
            "At least three independent source groups are needed to create train, "
            "validation, and test splits without leakage."
        )
    ordered = sorted(
        groups,
        key=lambda group: hashlib.sha256(
            (str(seed) + ":" + "|".join(sorted(group))).encode("utf-8")
        ).hexdigest(),
    )
    n_test = max(1, int(len(ordered) * test_fraction))
    n_validation = max(1, int(len(ordered) * validation_fraction))
    if n_test + n_validation >= len(ordered):
        n_test, n_validation = 1, 1
    assignment = {}
    for group in ordered[:n_test]:
        assignment.update({source_id: "test" for source_id in group})
    for group in ordered[n_test:n_test + n_validation]:
        assignment.update({source_id: "validation" for source_id in group})
    for group in ordered[n_test + n_validation:]:
        assignment.update({source_id: "train" for source_id in group})
    return assignment


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_outputs(examples, assignment, groups, output_dir, raw_path, registry_path, duplicate_count, seed):
    output_dir.mkdir(parents=True, exist_ok=True)
    by_split = defaultdict(list)
    for row in examples:
        result = dict(row)
        result["split"] = assignment[row["source_id"]]
        by_split[result["split"]].append(result)

    for split in ("train", "validation", "test"):
        path = output_dir / f"sft_{split}.jsonl"
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in by_split[split]),
            encoding="utf-8",
        )
    assignment_path = output_dir / "source_split_assignments.csv"
    with assignment_path.open("w", encoding="utf-8", newline="") as assignment_file:
        writer = csv.writer(assignment_file)
        writer.writerow(["source_id", "split"])
        writer.writerows(sorted(assignment.items()))

    manifest = {
        "raw_file": raw_path.name,
        "raw_sha256": sha256_file(raw_path),
        "source_registry_file": registry_path.name,
        "source_registry_sha256": sha256_file(registry_path),
        "seed": seed,
        "deduplication": "Exact normalized task/instruction/input/output duplicates removed; conflicting exact prompts rejected.",
        "removed_exact_duplicates": duplicate_count,
        "source_group_count": len(groups),
        "split_counts": {split: len(by_split[split]) for split in ("train", "validation", "test")},
        "source_counts": {
            split: sum(value == split for value in assignment.values())
            for split in ("train", "validation", "test")
        },
        "split_assignment_file": assignment_path.name,
        "note": "Review source split assignments and update the source registry before training.",
    }
    (output_dir / "data_prep_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def main(input_path, registry_path, output_dir, seed, validation_fraction, test_fraction):
    registry = load_registry(registry_path)
    examples = load_examples(input_path, registry)
    examples, duplicate_count = deduplicate(examples)
    groups = source_groups(examples)
    assignment = make_splits(groups, seed, validation_fraction, test_fraction)
    validate_split_permissions(registry, assignment)
    return write_outputs(
        examples, assignment, groups, output_dir, input_path, registry_path, duplicate_count, seed
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Reviewed raw SFT JSONL")
    parser.add_argument("--registry", type=Path, default=Path(__file__).parent / "data" / "source_registry.csv")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "data" / "processed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    args = parser.parse_args()
    report = main(
        args.input.resolve(), args.registry.resolve(), args.output.resolve(), args.seed,
        args.validation_fraction, args.test_fraction,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
