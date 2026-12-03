"""Aggregate human factuality annotations for exact summary outputs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


DEFAULT_DATA = Path(__file__).parent / "data" / "summary_eval_dev.jsonl"
ALLOWED_SUPPORT_LABELS = {"supported", "unsupported", "uncertain"}
ALLOWED_SPLITS = {"development", "validation", "test"}


def validate_record(record, line_number):
    required = {
        "document_id", "source_id", "split", "total_pages", "summary_text", "claims", "key_facts"
    }
    missing = required - record.keys()
    if missing:
        raise ValueError(f"Line {line_number} missing required fields: {sorted(missing)}")
    if record["split"] not in ALLOWED_SPLITS:
        raise ValueError(f"Line {line_number}: invalid split {record['split']!r}")
    if not isinstance(record["total_pages"], int) or record["total_pages"] < 1:
        raise ValueError(f"Line {line_number}: total_pages must be a positive integer")

    claim_ids = set()
    for claim in record["claims"]:
        for key in ("claim_id", "text", "support_label", "evidence_pages", "cited_pages"):
            if key not in claim:
                raise ValueError(f"Line {line_number}: claim missing {key!r}")
        if claim["support_label"] not in ALLOWED_SUPPORT_LABELS:
            raise ValueError(f"Line {line_number}: invalid support label")
        if claim["claim_id"] in claim_ids:
            raise ValueError(f"Line {line_number}: duplicate claim_id {claim['claim_id']!r}")
        claim_ids.add(claim["claim_id"])
        if claim["support_label"] == "supported" and not claim["evidence_pages"]:
            raise ValueError(f"Line {line_number}: supported claims require evidence_pages")
        for page in claim["evidence_pages"] + claim["cited_pages"]:
            if not isinstance(page, int) or page < 1 or page > record["total_pages"]:
                raise ValueError(f"Line {line_number}: invalid page number {page!r}")

    for fact in record["key_facts"]:
        for key in ("fact_id", "text", "evidence_pages", "covered_by_claim_ids"):
            if key not in fact:
                raise ValueError(f"Line {line_number}: key fact missing {key!r}")
        unknown_claims = set(fact["covered_by_claim_ids"]) - claim_ids
        if unknown_claims:
            raise ValueError(f"Line {line_number}: key fact references unknown claims {sorted(unknown_claims)}")
        for page in fact["evidence_pages"]:
            if not isinstance(page, int) or page < 1 or page > record["total_pages"]:
                raise ValueError(f"Line {line_number}: invalid key-fact evidence page {page!r}")


def score_record(record):
    claims = record["claims"]
    audited = [c for c in claims if c["support_label"] in {"supported", "unsupported"}]
    supported = [c for c in audited if c["support_label"] == "supported"]
    unsupported = [c for c in audited if c["support_label"] == "unsupported"]
    uncertain = [c for c in claims if c["support_label"] == "uncertain"]
    cited_supported = [c for c in supported if c["cited_pages"]]
    accurate_cited = [
        c for c in cited_supported
        if set(c["cited_pages"]) & set(c["evidence_pages"])
    ]
    covered_claim_ids = {
        c["claim_id"] for c in supported
    }
    key_facts = record["key_facts"]
    covered_facts = [
        fact for fact in key_facts
        if set(fact["covered_by_claim_ids"]) & covered_claim_ids
    ]

    return {
        "document_id": record["document_id"],
        "split": record["split"],
        "summary_claim_count": len(claims),
        "audited_claim_count": len(audited),
        "supported_claim_count": len(supported),
        "unsupported_claim_count": len(unsupported),
        "uncertain_claim_count": len(uncertain),
        "unsupported_claim_rate": len(unsupported) / len(audited) if audited else None,
        "key_fact_count": len(key_facts),
        "omitted_key_fact_count": len(key_facts) - len(covered_facts),
        "key_fact_omission_rate": (len(key_facts) - len(covered_facts)) / len(key_facts)
        if key_facts else None,
        "supported_claims_with_citation": len(cited_supported),
        "citation_coverage": len(cited_supported) / len(supported) if supported else None,
        "accurate_citations": len(accurate_cited),
        "citation_accuracy": len(accurate_cited) / len(cited_supported)
        if cited_supported else None,
        "unsupported_claims_with_citations": sum(bool(c["cited_pages"]) for c in unsupported),
    }


def aggregate(rows):
    sums = {
        key: sum(row[key] for row in rows)
        for key in (
            "audited_claim_count", "supported_claim_count", "unsupported_claim_count",
            "uncertain_claim_count", "key_fact_count", "omitted_key_fact_count",
            "supported_claims_with_citation", "accurate_citations",
            "unsupported_claims_with_citations",
        )
    }
    audited = sums["audited_claim_count"]
    supported = sums["supported_claim_count"]
    cited_supported = sums["supported_claims_with_citation"]
    key_facts = sums["key_fact_count"]
    return {
        "documents": len(rows),
        **sums,
        "unsupported_claim_rate": sums["unsupported_claim_count"] / audited if audited else None,
        "key_fact_omission_rate": sums["omitted_key_fact_count"] / key_facts if key_facts else None,
        "citation_coverage": cited_supported / supported if supported else None,
        "citation_accuracy": sums["accurate_citations"] / cited_supported if cited_supported else None,
    }


def evaluate(path):
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        validate_record(record, line_number)
        records.append(record)

    document_splits = {}
    source_splits = defaultdict(set)
    document_ids = set()
    for record in records:
        doc_id = record["document_id"]
        if doc_id in document_ids:
            raise ValueError(f"Duplicate document_id {doc_id!r}; use one record per document output")
        document_ids.add(doc_id)
        old_split = document_splits.setdefault(doc_id, record["split"])
        if old_split != record["split"]:
            raise ValueError(f"Document {doc_id!r} crosses data splits")
        source_splits[record["source_id"]].add(record["split"])
    leakage = {source: sorted(splits) for source, splits in source_splits.items() if len(splits) > 1}
    if leakage:
        raise ValueError(f"Source editions cross data splits: {leakage}")

    scored = [score_record(record) for record in records]
    by_split = defaultdict(list)
    for row in scored:
        by_split[row["split"]].append(row)
    return {
        "dataset": str(path),
        "note": "Manual annotations for the exact saved outputs; this scorer does not judge factuality automatically.",
        "documents": len(scored),
        "overall": aggregate(scored),
        "by_split": {
            split: {"aggregate": aggregate(rows), "documents": rows}
            for split, rows in sorted(by_split.items())
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.input), indent=2, ensure_ascii=False))
