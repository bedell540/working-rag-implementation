import numpy as np
import ollama
from google import genai
from google.genai import types

from config import get_default_model, get_embedding_provider


def embed_texts_ollama(
    texts: list[str],
    model: str = "nomic-embed-text",
    task_type: str | None = None,
    batch_size: int = 128,
) -> np.ndarray:
    """Embed texts locally using Ollama's /api/embed endpoint.

    Applies retrieval prefixes (search_document / search_query for nomic models)
    and batches requests to prevent runner limits.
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


def embed_texts_google(
    texts: list[str],
    model: str = "text-embedding-004",
    task_type: str | None = None,
    batch_size: int = 100,
) -> np.ndarray:
    """Embed texts using Google GenAI (Vertex AI or Gemini API)."""
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)

    client = genai.Client()
    config = types.EmbedContentConfig(task_type=task_type) if task_type else None

    raw_embeddings: list[list[float]] = []
    step = batch_size if batch_size and batch_size > 0 else len(texts)
    for i in range(0, len(texts), step):
        batch = texts[i : i + step]
        resp = client.models.embed_content(
            model=model,
            contents=batch,
            config=config,
        )
        if not resp.embeddings:
            raise RuntimeError(f"Google GenAI returned no embeddings for model '{model}'.")
        for emb in resp.embeddings:
            raw_embeddings.append(emb.values)

    vectors = np.array(raw_embeddings, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12
    return vectors / norms


def embed_texts(
    texts: list[str],
    model: str | None = None,
    provider: str | None = None,
    task_type: str | None = None,
    batch_size: int | None = None,
) -> np.ndarray:
    """Embed texts using either Google (Vertex AI / Gemini) or local Ollama.

    If provider is not specified, auto-detects from environment variables (.env).
    """
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)

    # Infer provider from model name if model is explicitly specified without provider
    if model and not provider:
        if "nomic" in model.lower():
            resolved_provider = "ollama"
        elif "text-embedding" in model.lower() or "gemini" in model.lower():
            resolved_provider = "google"
        else:
            resolved_provider = get_embedding_provider()
    else:
        resolved_provider = (provider or get_embedding_provider()).lower()

    if resolved_provider in ("google", "vertexai", "gemini", "vertex"):
        resolved_model = model or get_default_model("google")
        bs = batch_size if batch_size is not None else 100
        return embed_texts_google(
            texts=texts,
            model=resolved_model,
            task_type=task_type,
            batch_size=bs,
        )
    elif resolved_provider == "ollama":
        resolved_model = model or get_default_model("ollama")
        bs = batch_size if batch_size is not None else 128
        return embed_texts_ollama(
            texts=texts,
            model=resolved_model,
            task_type=task_type,
            batch_size=bs,
        )
    else:
        raise ValueError(
            f"Unsupported embedding provider '{resolved_provider}'. Must be 'google' or 'ollama'."
        )
