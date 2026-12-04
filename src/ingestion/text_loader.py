from pathlib import Path

from langchain_core.documents import Document


def load_text_file(file_path: str | Path) -> Document:

    file_path = Path(file_path)

    # 1. Validate file
    if not file_path.is_file():
        raise FileNotFoundError(file_path)

    # 2. Validate extension
    suffix = file_path.suffix.lower()

    if suffix not in {".txt", ".md", ".mdx"}:
        raise ValueError(f"Unsupported file type: {suffix}")

    # 3. Read file content
    text = file_path.read_text(
        encoding="utf-8"
    ).strip()

    if not text:
        raise ValueError("File is empty")

    # 4. Identify source type
    source_type = (
        "markdown"
        if suffix in {".md", ".mdx"}
        else "txt"
    )

    # 5. Create Document
    document = Document(
        page_content=text,
        metadata={
            "source": str(file_path),
            "source_type": source_type,
            "file_name": file_path.name
        }
    )

    return document