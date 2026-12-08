import json
import re
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi


def clean_str(value: Any) -> str:
    """Turn None or non-string values into a clean stripped string."""
    if value is None:
        return ""
    return str(value).strip()


def clean_naics(value: Any) -> list[str]:
    """Ensure NAICS is always a clean list of strings."""
    if isinstance(value, list):
        return [clean_str(item) for item in value if clean_str(item)]
    text = clean_str(value)
    return [text] if text else []


def ingest_psc_record(record: dict[str, Any]) -> dict[str, Any]:
    """Convert one raw PSC dictionary into a clean record with searchable text."""
    psc_code = clean_str(record.get("PSC"))
    short_name = clean_str(record.get("shortName"))
    long_name = clean_str(record.get("longName"))
    includes = clean_str(record.get("includes"))
    excludes = clean_str(record.get("excludes"))
    parent_cat = clean_str(record.get("spendCategoryParent"))
    parent_title = clean_str(record.get("spendCategoryParentTitle"))
    spend_cat = clean_str(record.get("spendCategory"))
    spend_title = clean_str(record.get("spendCategoryTitle"))
    occ = clean_str(record.get("OCC"))
    occ_desc = clean_str(record.get("OCCDesc"))
    start_date = clean_str(record.get("startDate"))
    naics_list = clean_naics(record.get("NAICS"))

    searchable_text = "\n".join(
        [
            f"PSC: {psc_code}",
            f"Short Name: {short_name}",
            f"Long Name: {long_name}",
            f"Spend Category: {parent_title} ({parent_cat}) > {spend_title} ({spend_cat})",
            f"OCC: {occ_desc} ({occ})",
            f"NAICS: {', '.join(naics_list)}",
            f"Includes: {includes}",
            f"Excludes: {excludes}",
            f"Start Date: {start_date}",
        ]
    )

    return {
        "id": f"psc_{psc_code}",
        "psc": psc_code,
        "text": searchable_text,
        "metadata": {
            "psc": psc_code,
            "shortName": short_name,
            "longName": long_name,
            "includes": includes,
            "excludes": excludes,
            "spendCategory": spend_cat,
            "spendCategoryTitle": spend_title,
            "spendCategoryParent": parent_cat,
            "spendCategoryParentTitle": parent_title,
            "NAICS": naics_list,
            "OCC": occ,
            "OCCDesc": occ_desc,
            "startDate": start_date,
        },
    }


def load_pscs(json_path: str | Path) -> list[dict[str, Any]]:
    """Load a JSON list of PSC records from disk and ingest each one."""
    path = Path(json_path)
    with path.open("r", encoding="utf-8") as f:
        raw_records = json.load(f)

    if not isinstance(raw_records, list):
        raise ValueError("Expected top-level JSON structure to be a list of PSC objects.")

    return [ingest_psc_record(rec) for rec in raw_records]


def tokenize(text: str) -> list[str]:
    """Split text into lowercase alphanumeric tokens, keeping codes like 1005 and 332994."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Search:
    """Simple keyword search index over ingested PSC records."""

    def __init__(self, records: list[dict[str, Any]]):
        self.records = records
        tokenized_docs = [tokenize(rec["text"]) for rec in records]
        self.bm25 = BM25Okapi(tokenized_docs)

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        query_tokens = tokenize(query)
        scores = self.bm25.get_scores(query_tokens)

        # Pair each record with its BM25 score and sort highest-first
        ranked = sorted(
            zip(self.records, scores),
            key=lambda pair: pair[1],
            reverse=True,
        )[:top_k]

        results = []
        for rec, score in ranked:
            results.append(
                {
                    "psc": rec["psc"],
                    "score": round(float(score), 4),
                    "longName": rec["metadata"]["longName"],
                    "includes": rec["metadata"]["includes"],
                    "excludes": rec["metadata"]["excludes"],
                }
            )
        return results


if __name__ == "__main__":
    records = load_pscs("data/pscs.json")
    keyword_index = BM25Search(records)

    for q in ["1005 brushes", "332999 bayonets", "aircraft turrets"]:
        print(f"\nQuery: {q}")
        for hit in keyword_index.search(q, top_k=2):
            print(" ", hit)