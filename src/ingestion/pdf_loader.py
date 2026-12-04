from pathlib import Path

import pymupdf
from langchain_core.documents import Document


def load_pdf(file_path: str | Path) -> list[Document]:

    file_path = Path(file_path)

    # 1. Validate file
    if not file_path.is_file():
        raise FileNotFoundError(file_path)

    if file_path.suffix.lower() != ".pdf":
        raise ValueError("Expected a PDF file")

    documents = []

    # 2. Open PDF
    with pymupdf.open(file_path) as pdf:

        # 3. Extract text from each page
        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text("text").strip()

            if not text:
                continue

            # 4. Create Document
            document = Document(
                page_content=text,
                metadata={
                    "source": str(file_path),
                    "source_type": "pdf",
                    "file_name": file_path.name,
                    "page": page_number,
                }
            )

            documents.append(document)

    if not documents:
        raise ValueError("No extractable text found in PDF")

    return documents