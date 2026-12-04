# RAG Technical Documentation Assistant

A small Retrieval-Augmented Generation (RAG) project over selected Python, Hugging Face Transformers, and LangChain documentation. The implementation keeps the pipeline explicit while using LangChain components consistently.

## Architecture

```text
Source manifests
    ↓
Custom loaders (PDF / TXT / Markdown / web)
    ↓
LangChain Document objects
    ↓
RecursiveCharacterTextSplitter
    ↓
GeminiRetrievalEmbeddings (LangChain Embeddings)
    ↓
LangChain Chroma vector store
    ↓
LangChain retriever
    ↓
ChatPromptTemplate + ChatGoogleGenerativeAI
    ↓
LCEL RAG chain
```

The loaders remain custom because the project uses page-by-page PDF extraction and a targeted web-content selector. Their outputs are already normalized to LangChain `Document` objects. The embedding, vector-store, retrieval, prompt, chat-model, and chain stages use LangChain integrations.

## Setup

The project targets the Python version declared in `pyproject.toml` and uses `uv` for dependency management.

```bash
uv sync
cp .env.example .env
```

Add your Gemini API key to `.env` using either `GOOGLE_API_KEY` or `GEMINI_API_KEY`. Do not commit `.env`.

## Run the notebooks

1. Open `notebook/01_build_knowledge_base.ipynb` to load sources, split documents, and index chunks.
2. Keep `RUN_INDEXING = False` unless you intend to make embedding API calls. Set it to `True` only when your Gemini embedding quota is available.
3. Open `notebook/02_rag_query_demo.ipynb` to run the query-time pipeline. `RUN_RAG_DEMO` is disabled by default to avoid accidental API calls.
4. `notebook/RAG_Transformer_PDF_LangChain.ipynb` is a separate, self-contained teaching notebook for one Transformer PDF. It intentionally does not import the project's `src` modules.

## Important: existing vector index compatibility

The project already contains a Chroma collection named `rag_knowledge_base` in `chroma_db/`. Its vectors use `gemini-embedding-001` with 3,072 dimensions and cosine distance. The updated LangChain adapter keeps those settings and uses the same deterministic IDs (`chunk-00000`, `chunk-00001`, ...).

The indexing function checks existing IDs and verifies that stored text and metadata still match the current chunk list. It only embeds missing chunks. **Do not change the source manifests, source ordering, chunk size, or chunk overlap while resuming this existing index.** If you intentionally change the corpus or embedding model/dimensions, build a separate collection instead of mixing vectors.

## Environment variables

See `.env.example`. The defaults preserve the current project configuration:

- Embedding model: `gemini-embedding-001`
- Embedding dimensions: `3072`
- Embedding task types: `RETRIEVAL_DOCUMENT` for chunks and `RETRIEVAL_QUERY` for questions
- Vector store: Chroma at `chroma_db/`, collection `rag_knowledge_base`
- Generation model: `gemini-3.8-flash`

## Source layout

- `src/ingestion/`: custom loaders that return LangChain `Document` objects.
- `src/processing/`: document chunking with LangChain text splitters.
- `src/embeddings/`: LangChain-compatible Gemini embedding adapter.
- `src/vector_store/`: LangChain Chroma operations and safe resume indexing.
- `src/retrieval/`: retriever construction.
- `src/generation/`: prompt, Gemini chat model, and LCEL RAG chain.
- `src/settings.py`: shared environment/configuration settings.
