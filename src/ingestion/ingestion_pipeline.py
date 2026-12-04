from pathlib import Path
from collections import Counter

from langchain_core.documents import Document

from .web_loader import load_web_page
from .pdf_loader import load_pdf
from .text_loader import load_text_file


def read_manifest(manifest_path: str | Path) -> list[str]:

    manifest_path = Path(manifest_path)

    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)

    entries = []

    for line in manifest_path.read_text(
        encoding="utf-8"
    ).splitlines():

        line = line.strip()

        if line and not line.startswith("#"):
            entries.append(line)

    return entries


def load_local_sources(
    manifest_path: str | Path
) -> list[Document]:

    sources = read_manifest(manifest_path)

    documents = []

    for source in sources:

        file_path = Path(source)
        suffix = file_path.suffix.lower()

        if suffix == ".pdf":

            documents.extend(load_pdf(file_path))

        elif suffix in {".txt", ".md", ".mdx"}:

            documents.append(load_text_file(file_path))

        else:
            raise ValueError(
                f"Unsupported file type: {suffix}"
            )

    return documents


def load_web_sources(
    manifest_path: str | Path
) -> list[Document]:

    urls = read_manifest(manifest_path)

    documents = []

    for url in urls:

        try:
            document = load_web_page(url)

            documents.append(document)

            print(f"[WEB OK] {document.metadata['title']}")

        except Exception as error:

            print(f"[WEB FAILED] {url}")
            print(f"Reason: {error}")

    return documents


def load_knowledge_base(
    local_manifest: str | Path,
    web_manifest: str | Path
) -> list[Document]:

    local_documents = load_local_sources(local_manifest)

    web_documents = load_web_sources(web_manifest)

    all_documents = local_documents + web_documents

    print("\n========== INGESTION SUMMARY ==========")

    print(f"Local documents: {len(local_documents)}")
    print(f"Web documents: {len(web_documents)}")
    print(f"Total documents: {len(all_documents)}")

    print("\nDocuments by source type:")

    counts = Counter(
        document.metadata["source_type"]
        for document in all_documents
    )

    for source_type, count in counts.items():
        print(f"{source_type}: {count}")

    return all_documents