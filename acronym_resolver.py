"""Rules-based, context-sensitive resolver for the local defence glossary."""

import json
import re
from pathlib import Path


GLOSSARY_PATH = Path(__file__).parent / "data" / "defence_glossary.json"
with GLOSSARY_PATH.open("r", encoding="utf-8") as glossary_file:
    DEFENCE_GLOSSARY = json.load(glossary_file)


def _contains_context_cue(text, cue):
    pattern = r"(?<!\w)" + re.escape(cue) + r"(?!\w)"
    return re.search(pattern, text, re.IGNORECASE) is not None


def resolve_domain_terms(pages):
    """Resolve glossary terms only when nearby document text supports them.

    Each page is a mapping with ``page`` and ``text`` keys. Every mention is
    retained so the UI and evaluator can see unresolved cases as well as hits.
    """
    results = []
    for entry in DEFENCE_GLOSSARY["entries"]:
        occurrence_rows = []
        patterns = [
            re.compile(r"(?<!\w)" + re.escape(form) + r"(?!\w)", re.IGNORECASE)
            for form in entry["forms"]
        ]

        for page in pages:
            text = page["text"]
            for pattern in patterns:
                for match in pattern.finditer(text):
                    start = max(0, match.start() - 180)
                    end = min(len(text), match.end() + 180)
                    context = text[start:end].replace("\n", " ")
                    selected = None
                    for candidate in entry["candidates"]:
                        if any(_contains_context_cue(context, cue)
                               for cue in candidate["avoid_any"]):
                            continue
                        if any(_contains_context_cue(context, cue)
                               for cue in candidate["context_any"]):
                            selected = candidate
                            break
                    occurrence_rows.append({
                        "page": page["page"],
                        "context": context,
                        "candidate": selected,
                    })

        if occurrence_rows:
            resolved = [row for row in occurrence_rows if row["candidate"]]
            results.append({
                "term": entry["term"],
                "type": entry["type"],
                "occurrences": occurrence_rows,
                "resolved_count": len(resolved),
                "total_count": len(occurrence_rows),
                "candidate": resolved[0]["candidate"] if resolved else None,
                "evidence": resolved[0] if resolved else occurrence_rows[0],
            })
    return results
