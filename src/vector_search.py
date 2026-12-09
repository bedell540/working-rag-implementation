from typing import Any

from embeddings import embed_texts


class VectorSearch:
    """Semantic similarity search over ingested PSC records using cosine similarity."""

    def __init__(self, records: list[dict[str, Any]], model: str = "nomic-embed-text"):
        self.records = records
        self.model = model
        self.doc_matrix = embed_texts(
            [rec["text"] for rec in records],
            model=self.model,
            task_type="RETRIEVAL_DOCUMENT",
        )

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        query_vec = embed_texts([query], model=self.model, task_type="RETRIEVAL_QUERY")[0]
        # Because both doc_matrix rows and query_vec are unit-normalized, dot product == cosine similarity
        scores = self.doc_matrix @ query_vec

        ranked = sorted(
            zip(self.records, scores),
            key=lambda pair: pair[1],
            reverse=True,
        )[:top_k]

        return [
            {
                "psc": rec["psc"],
                "score": round(float(score), 4),
                "longName": rec["metadata"]["longName"],
                "includes": rec["metadata"]["includes"],
                "excludes": rec["metadata"]["excludes"],
            }
            for rec, score in ranked
        ]
