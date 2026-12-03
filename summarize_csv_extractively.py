"""Create a row-cited, extractive summary from the supplied investment CSV."""

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).parent
DEFAULT_INPUT = ROOT / "data" / "raw" / "Rajya_Sabha_Session_234_AU1332_1.csv"
DEFAULT_OUTPUT = ROOT / "runs" / "rs234_au1332_extractive" / "summary.txt"
REQUIRED_COLUMNS = {
    "S. NO.",
    "NAME OF THE INDIAN COMPANY",
    "NAME OF THE JV COMPANY",
    "PROPOSED FOREIGN INVESTMENT",
    "AMOUNT INVOLVED",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_table(path):
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames:
            raise ValueError("CSV has no header row")
        headers = [value.strip() for value in reader.fieldnames]
        missing = REQUIRED_COLUMNS - set(headers)
        if missing:
            raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
        rows = []
        total = None
        for raw in reader:
            row = {key.strip(): (value or "").strip() for key, value in raw.items() if key}
            marker = row["S. NO."]
            if marker.casefold().startswith("total"):
                total = row
            elif marker.isdigit():
                rows.append(row)
        if not rows:
            raise ValueError("CSV contains no numbered rows")
        if total is None:
            raise ValueError("CSV has no total row")
        return rows, total


def render_summary(rows, total):
    row_range = f"Rows {rows[0]['S. NO.']}-{rows[-1]['S. NO.']}"
    lines = [
        f"- The table has {len(rows)} numbered foreign-investment entries. [{row_range}]",
        "- Amounts shown in the table:",
    ]
    for row in rows:
        lines.append(
            f"  - Row {row['S. NO.']}: {row['AMOUNT INVOLVED']} [Row {row['S. NO.']}]"
        )
    lines.append(f"  - Reported total: {total['AMOUNT INVOLVED']} [Total row]")
    lines.append("- Proposed foreign-investment entries, copied from their table cells:")
    for row in rows:
        lines.append(
            f"  - Row {row['S. NO.']}: {row['NAME OF THE INDIAN COMPANY']} | "
            f"{row['NAME OF THE JV COMPANY']} | "
            f"{row['PROPOSED FOREIGN INVESTMENT']} | "
            f"{row['AMOUNT INVOLVED']} [Row {row['S. NO.']}]"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    input_path = args.input.resolve()
    output_path = args.output.resolve()
    rows, total = read_table(input_path)
    summary = render_summary(rows, total)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(summary + "\n", encoding="utf-8")
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "method": "deterministic extractive table rendering; no language model",
        "source_id": "RS234-AU1332-CSV",
        "split": "development",
        "input_file": input_path.name,
        "input_sha256": sha256_file(input_path),
        "numbered_rows": len(rows),
        "output_file": output_path.name,
        "review_status": "pending manual row check",
        "quality_metric": None,
    }
    output_path.with_name("run.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(summary)
    print(f"\nSaved extractive summary to {output_path}")


if __name__ == "__main__":
    main()
