"""Load a web page and normalize its main text to a LangChain Document."""

from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document


def load_web_page(url: str) -> Document:
    """Fetch a documentation page and extract its primary content area."""
    headers = {"User-Agent": "RAG-Mini-Project/1.0"}
    response = requests.get(url, headers=headers, timeout=20)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    # Hugging Face documentation uses div.prose-doc; the other selectors are
    # fallbacks for sources with a more conventional HTML structure.
    content = (
        soup.select_one("div.prose-doc")
        or soup.find("article")
        or soup.find("main")
        or soup.body
    )

    if content is None:
        raise ValueError("Could not find webpage content")

    for tag in content.select(
        "script, style, noscript, nav, footer, aside, button, svg"
    ):
        tag.decompose()

    heading = content.find("h1")
    title = (
        heading.get_text(" ", strip=True)
        if heading
        else urlparse(url).path or urlparse(url).netloc
    )
    text = content.get_text(separator="\n", strip=True)

    if not text:
        raise ValueError("No extractable text found on webpage")

    return Document(
        page_content=text,
        metadata={
            "source": url,
            "source_type": "web",
            "title": title,
            "domain": urlparse(url).netloc,
        },
    )
