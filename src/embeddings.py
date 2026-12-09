import numpy as np
import ollama


def embed_texts(
    texts: list[str],
    model: str = "nomic-embed-text",
    task_type: str | None = None,
    batch_size: int = 128,
) -> np.ndarray:
    """Embed texts locally using Ollama's /api/embed endpoint.

    Optionally applies retrieval prefixes (e.g. search_document / search_query for nomic models)
    and batches requests to keep within Ollama token and payload limits.
    """
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)

    formatted_texts = texts
    if task_type:
        prefix = ""
        if task_type in ("RETRIEVAL_DOCUMENT", "search_document"):
            prefix = "search_document: "
        elif task_type in ("RETRIEVAL_QUERY", "search_query"):
            prefix = "search_query: "

        if prefix:
            formatted_texts = [
                f"{prefix}{t}" if not t.startswith(prefix) else t
                for t in texts
            ]

    raw_embeddings: list[list[float]] = []
    step = batch_size if batch_size and batch_size > 0 else len(formatted_texts)
    for i in range(0, len(formatted_texts), step):
        batch = formatted_texts[i : i + step]
        resp = ollama.embed(model=model, input=batch)
        batch_embeddings = (
            resp.get("embeddings")
            if isinstance(resp, dict)
            else getattr(resp, "embeddings", None)
        )
        if not batch_embeddings:
            raise RuntimeError(f"Ollama returned no embeddings for model '{model}'.")
        raw_embeddings.extend(batch_embeddings)

    vectors = np.array(raw_embeddings, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12
    return vectors / norms

