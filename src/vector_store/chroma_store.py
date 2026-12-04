"""Chroma vector-store operations implemented through LangChain."""

from __future__ import annotations

import time
from pathlib import Path

from langchain_core.documents import Document
from langchain_chroma import Chroma

from src.embeddings.embedding_model import GeminiRetrievalEmbeddings
from src.settings import (
    CHROMA_COLLECTION_NAME,
    CHROMA_PERSIST_DIRECTORY,
    EMBEDDING_BATCH_SIZE,
    PROJECT_ROOT,
)


def _resolve_persist_directory(persist_directory: str | Path | None) -> Path:
    path = Path(persist_directory) if persist_directory is not None else CHROMA_PERSIST_DIRECTORY
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def open_vector_store(
    persist_directory: str | Path | None = None,
    collection_name: str = CHROMA_COLLECTION_NAME,
    embedding_model: GeminiRetrievalEmbeddings | None = None,
) -> Chroma:
    """Open an existing collection; do not silently create an empty one."""
    database_path = _resolve_persist_directory(persist_directory)

    if not database_path.is_dir():
        raise FileNotFoundError(
            f"Chroma persistence directory does not exist: {database_path}"
        )

    return Chroma(
        collection_name=collection_name,
        embedding_function=embedding_model or GeminiRetrievalEmbeddings(),
        persist_directory=str(database_path),
        create_collection_if_not_exists=False,
    )


def get_or_create_vector_store(
    persist_directory: str | Path | None = None,
    collection_name: str = CHROMA_COLLECTION_NAME,
    embedding_model: GeminiRetrievalEmbeddings | None = None,
) -> Chroma:
    """Open the configured collection or create it with cosine distance."""
    database_path = _resolve_persist_directory(persist_directory)
    database_path.mkdir(parents=True, exist_ok=True)

    return Chroma(
        collection_name=collection_name,
        embedding_function=embedding_model or GeminiRetrievalEmbeddings(),
        persist_directory=str(database_path),
        collection_metadata={"hnsw:space": "cosine"},
        create_collection_if_not_exists=True,
    )


def _chunk_id(index: int) -> str:
    """Keep the stable ID scheme used by the original project."""
    return f"chunk-{index:05d}"


def get_indexed_chunk_ids(
    chunks: list[Document],
    vector_store: Chroma,
) -> set[str]:
    """Return IDs already present for this exact ordered chunk list."""
    candidate_ids = [_chunk_id(index) for index in range(len(chunks))]
    stored_documents = vector_store.get_by_ids(candidate_ids)
    return {document.id for document in stored_documents if document.id is not None}


def index_chunks(
    chunks: list[Document],
    persist_directory: str | Path | None = None,
    collection_name: str = CHROMA_COLLECTION_NAME,
    batch_size: int = EMBEDDING_BATCH_SIZE,
    sleep_seconds: float = 15.0,
) -> Chroma:
    """Embed and index missing chunks, resuming existing IDs safely.

    The IDs intentionally match the original implementation (chunk-00000,
    chunk-00001, ...), so the existing collection can be reused. Existing
    records are checked against the current chunk text and metadata before
    indexing continues. This prevents accidentally appending a changed corpus
    under old IDs.
    """
    if not chunks:
        raise ValueError("No chunks to index")
    if not 1 <= batch_size <= 100:
        raise ValueError("batch_size must be between 1 and 100")
    if sleep_seconds < 0:
        raise ValueError("sleep_seconds cannot be negative")

    vector_store = get_or_create_vector_store(
        persist_directory=persist_directory,
        collection_name=collection_name,
    )

    candidate_ids = [_chunk_id(index) for index in range(len(chunks))]
    stored_documents = vector_store.get_by_ids(candidate_ids)
    stored_by_id = {
        document.id: document
        for document in stored_documents
        if document.id is not None
    }

    # Do not continue with a shifted manifest/chunk order: existing vectors
    # would then point to different text than the current chunk list.
    for index, chunk in enumerate(chunks):
        chunk_id = candidate_ids[index]
        stored = stored_by_id.get(chunk_id)
        if stored is None:
            continue

        if (
            stored.page_content != chunk.page_content
            or stored.metadata != chunk.metadata
        ):
            raise ValueError(
                f"Existing record {chunk_id} does not match the current chunk. "
                "The source order or chunking settings may have changed. "
                "Do not resume this collection with a changed corpus; use a "
                "separate collection for a new index."
            )

    pending = [
        (candidate_ids[index], chunk)
        for index, chunk in enumerate(chunks)
        if candidate_ids[index] not in stored_by_id
    ]

    print("Already indexed:", len(stored_by_id))
    print("Remaining chunks:", len(pending))

    if not pending:
        print("All chunks are already indexed.")
        return vector_store

    total_batches = (len(pending) + batch_size - 1) // batch_size

    for start in range(0, len(pending), batch_size):
        batch_items = pending[start : start + batch_size]
        batch_ids = [chunk_id for chunk_id, _ in batch_items]
        batch_documents = [chunk for _, chunk in batch_items]

        # LangChain's VectorStore API calls the configured Embeddings object.
        vector_store.add_documents(
            documents=batch_documents,
            ids=batch_ids,
        )

        batch_number = start // batch_size + 1
        indexed_count = len(stored_by_id) + min(start + len(batch_items), len(pending))
        print(
            f"[STORED] Batch {batch_number}/{total_batches}"
            f" | Indexed for this corpus: {indexed_count}/{len(chunks)}"
        )

        if start + batch_size < len(pending) and sleep_seconds:
            time.sleep(sleep_seconds)

    print("\n========== INDEXING SUMMARY ==========")
    print("Total chunks:", len(chunks))
    print("Previously indexed:", len(stored_by_id))
    print("Newly indexed:", len(pending))

    return vector_store
