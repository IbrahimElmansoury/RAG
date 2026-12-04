"""LangChain-compatible Gemini embeddings for retrieval-augmented search."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from src.settings import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL_NAME,
    get_google_api_key,
)


class GeminiRetrievalEmbeddings(Embeddings):
    """Use Gemini with the correct task type for documents and search queries.

    LangChain vector stores call ``embed_documents`` when indexing and
    ``embed_query`` when searching. This adapter keeps those two Gemini task
    types separate while exposing LangChain's standard Embeddings interface.
    """

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        output_dimensionality: int = EMBEDDING_DIMENSIONS,
        batch_size: int = EMBEDDING_BATCH_SIZE,
    ) -> None:
        if output_dimensionality <= 0:
            raise ValueError("output_dimensionality must be positive")
        if not 1 <= batch_size <= 100:
            raise ValueError("batch_size must be between 1 and 100")

        self.model_name = model_name
        self.output_dimensionality = output_dimensionality
        self.batch_size = batch_size

        # Initialize the provider client only when an embedding is requested.
        # This allows local Chroma metadata/ID inspection without an API key.
        self._model: GoogleGenerativeAIEmbeddings | None = None

    def _get_model(self) -> GoogleGenerativeAIEmbeddings:
        if self._model is None:
            self._model = GoogleGenerativeAIEmbeddings(
                model=self.model_name,
                google_api_key=get_google_api_key(),
            )
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed source chunks using Gemini's RETRIEVAL_DOCUMENT task."""
        if not texts:
            return []
        if any(not text.strip() for text in texts):
            raise ValueError("Cannot embed empty document text")

        return self._get_model().embed_documents(
            texts,
            batch_size=self.batch_size,
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=self.output_dimensionality,
        )

    def embed_query(self, text: str) -> list[float]:
        """Embed a user question using Gemini's RETRIEVAL_QUERY task."""
        if not text.strip():
            raise ValueError("Cannot embed an empty query")

        return self._get_model().embed_query(
            text,
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=self.output_dimensionality,
        )


def create_embedding_model() -> GeminiRetrievalEmbeddings:
    """Build the project's configured LangChain Embeddings implementation."""
    return GeminiRetrievalEmbeddings()
