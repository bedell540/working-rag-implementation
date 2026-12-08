import json
from pathlib import Path
from typing import Any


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

    # One readable text summary per PSC so search has every field in context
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


if __name__ == "__main__":
    ingested = load_pscs("data/pscs.json")
    print(f"Ingested {len(ingested)} PSC records.\n")
    print(ingested[0]["text"])