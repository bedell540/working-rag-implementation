"""Convenience module re-exporting VectorSearch and embed_texts."""

from embeddings import embed_texts
from vector_search import VectorSearch

__all__ = ["VectorSearch", "embed_texts"]
