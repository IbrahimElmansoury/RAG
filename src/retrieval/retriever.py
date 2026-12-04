"""Retriever construction using LangChain's VectorStore retriever API."""

from __future__ import annotations

from langchain_core.retrievers import BaseRetriever
from langchain_chroma import Chroma

from src.vector_store.chroma_store import open_vector_store


def create_retriever(
    vector_store: Chroma | None = None,
    top_k: int = 4,
    search_type: str = "similarity",
    metadata_filter: dict | None = None,
) -> BaseRetriever:
    """Create a LangChain retriever over the project's Chroma collection."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    vector_store = vector_store or open_vector_store()
    search_kwargs: dict = {"k": top_k}

    if metadata_filter is not None:
        search_kwargs["filter"] = metadata_filter

    return vector_store.as_retriever(
        search_type=search_type,
        search_kwargs=search_kwargs,
    )
