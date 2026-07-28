"""Embedding model factory (local sentence-transformers)."""

from __future__ import annotations

from langchain_huggingface import HuggingFaceEmbeddings

from rag.config import Settings


def build_embeddings(settings: Settings) -> HuggingFaceEmbeddings:
    """Return a local embedding model — no extra API key required."""
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
