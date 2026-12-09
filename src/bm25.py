import re
from typing import Any

from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    """Split text into lowercase alphanumeric tokens, keeping codes like 1005 and 332994."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Search:
    """Keyword search index over ingested PSC records."""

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
