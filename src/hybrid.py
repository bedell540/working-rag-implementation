import sys
from pathlib import Path
from typing import Any

# Ensure src directory is in sys.path when executed directly
src_dir = Path(__file__).resolve().parent
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from bm25 import BM25Search
from loader import load_pscs
from vector_search import VectorSearch


class HybridSearch:
    """Combines BM25 keyword search and vector search using Reciprocal Rank Fusion."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        embed_model: str = "nomic-embed-text",
        provider: str | None = None,
    ):
        self.records = records
        self.bm25 = BM25Search(records)
        self.vector = VectorSearch(records, provider=provider, embed_model=embed_model)

    def search(
        self,
        query: str,
        top_k: int = 3,
        rrf_k: int = 60,
        candidate_k: int | None = None,
    ) -> list[dict[str, Any]]:
        n_docs = len(self.records)
        if n_docs == 0:
            return []

        limit = candidate_k if candidate_k is not None else n_docs

        bm25_hits = self.bm25.search(query, top_k=limit)
        vec_hits = self.vector.search(query, top_k=limit)

        # Map 1-based rank per PSC code from each retriever
        bm25_ranks = {hit["psc"]: rank + 1 for rank, hit in enumerate(bm25_hits)}
        vec_ranks = {hit["psc"]: rank + 1 for rank, hit in enumerate(vec_hits)}

        bm25_score_map = {hit["psc"]: hit["score"] for hit in bm25_hits}
        vec_score_map = {hit["psc"]: hit["score"] for hit in vec_hits}

        fused: list[dict[str, Any]] = []
        for rec in self.records:
            psc = rec["psc"]
            rrf_score = 0.0
            b_rank = bm25_ranks.get(psc)
            v_rank = vec_ranks.get(psc)

            if b_rank is not None:
                rrf_score += 1.0 / (rrf_k + b_rank)
            if v_rank is not None:
                rrf_score += 1.0 / (rrf_k + v_rank)

            fused.append(
                {
                    "psc": psc,
                    "rrf_score": round(rrf_score, 6),
                    "bm25_rank": b_rank,
                    "vector_rank": v_rank,
                    "bm25_score": bm25_score_map.get(psc, 0.0),
                    "vector_score": vec_score_map.get(psc, 0.0),
                    "longName": rec["metadata"]["longName"],
                    "includes": rec["metadata"]["includes"],
                }
            )

        fused.sort(key=lambda item: item["rrf_score"], reverse=True)
        return fused[:top_k]


if __name__ == "__main__":
    data_path = Path(__file__).resolve().parent.parent / "data" / "pscs.json"
    if not data_path.exists():
        data_path = Path("pscs.json")
    records = load_pscs(data_path)
    hybrid_index = HybridSearch(records[:50], embed_model="nomic-embed-text")

    for q in ["1005 brushes", "small firearms cleaning tools", "aircraft turrets"]:
        print(f"\nHybrid Query: {q}")
        for hit in hybrid_index.search(q, top_k=2):
            print(" ", hit)
