from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


def split_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[Document]:

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )

    chunks = []

    for document in documents:

        document_chunks = splitter.split_documents(
            [document]
        )

        for index, chunk in enumerate(document_chunks):

            chunk.metadata["chunk_index"] = index

            chunks.append(chunk)

    return chunks