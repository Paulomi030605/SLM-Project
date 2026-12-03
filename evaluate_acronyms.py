"""Score the local context resolver on a JSONL-labelled development set."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from acronym_resolver import resolve_domain_terms


DEFAULT_DATA = Path(__file__).parent / "data" / "acronym_eval_dev.jsonl"


def normalise(value):
    if value is None:
        return None
    return re.sub(r"\s+", " ", value).strip().casefold()


def score_group(rows):
    total = len(rows)
    answered = sum(row["predicted_expansion"] is not None for row in rows)
    expected_answerable = sum(row["expected_expansion"] is not None for row in rows)
    exact = sum(row["correct"] for row in rows)
    answered_correct = sum(
        row["correct"] for row in rows
        if row["predicted_expansion"] is not None
    )
    false_answers = sum(
        row["expected_expansion"] is None
        and row["predicted_expansion"] is not None
        for row in rows
    )
    missed_answers = sum(
        row["expected_expansion"] is not None
        and row["predicted_expansion"] is None
        for row in rows
    )
    return {
        "examples": total,
        "exact_accuracy": exact / total if total else None,
        "coverage": answered / total if total else None,
        "accuracy_when_answered": answered_correct / answered if answered else None,
        "answerable_examples": expected_answerable,
        "missed_answer_count": missed_answers,
        "missed_answer_rate": missed_answers / expected_answerable if expected_answerable else None,
        "unanswerable_examples": total - expected_answerable,
        "false_answer_count": false_answers,
        "false_answer_rate": false_answers / (total - expected_answerable)
        if total > expected_answerable else None,
        "correct_abstention_count": (total - expected_answerable) - false_answers,
    }


def evaluate(path):
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        for key in ("id", "term", "context", "expected_expansion", "category"):
            if key not in item:
                raise ValueError(f"Line {line_number} is missing required field {key!r}")

        predictions = resolve_domain_terms([{"page": 1, "text": item["context"]}])
        match = next(
            (result for result in predictions
             if result["term"].casefold() == item["term"].casefold()),
            None,
        )
        predicted = match["candidate"]["expansion"] if match and match["candidate"] else None
        rows.append({
            "id": item["id"],
            "term": item["term"],
            "category": item["category"],
            "expected_expansion": item["expected_expansion"],
            "predicted_expansion": predicted,
            "correct": normalise(predicted) == normalise(item["expected_expansion"]),
        })

    by_term = defaultdict(list)
    by_category = defaultdict(list)
    for row in rows:
        by_term[row["term"]].append(row)
        by_category[row["category"]].append(row)

    return {
        "dataset": str(path),
        "note": "Development-set scores only; not a held-out test result.",
        "overall": score_group(rows),
        "by_term": {key: score_group(value) for key, value in sorted(by_term.items())},
        "by_category": {
            key: score_group(value) for key, value in sorted(by_category.items())
        },
        "examples": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=DEFAULT_DATA,
        help="Labelled JSONL development examples (default: data/acronym_eval_dev.jsonl)",
    )
    args = parser.parse_args()
    print(json.dumps(evaluate(args.input), indent=2, ensure_ascii=False))
