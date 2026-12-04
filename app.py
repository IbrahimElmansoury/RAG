from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.generation.rag_chain import build_rag_chain  # noqa: E402
from src.retrieval.retriever import create_retriever  # noqa: E402
from src.settings import (  # noqa: E402
    CHROMA_COLLECTION_NAME,
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL_NAME,
    GENERATION_MODEL_NAME,
    get_google_api_key,
)
from src.vector_store.chroma_store import open_vector_store  # noqa: E402


# -----------------------------------------------------------------------------
# Page setup and visual style
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="RAG Knowledge Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #0b1020;
        --panel: #121a2d;
        --panel-2: #172239;
        --line: rgba(148, 163, 184, 0.16);
        --text: #edf3ff;
        --muted: #97a6c2;
        --accent: #68e0c2;
        --accent-2: #8aa7ff;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 72% -8%, rgba(74, 105, 190, 0.20), transparent 38%),
            radial-gradient(ellipse at 8% 18%, rgba(42, 190, 160, 0.10), transparent 30%),
            var(--bg);
        color: var(--text);
    }

    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stToolbar"] { right: 1rem; }
    [data-testid="stMainBlockContainer"] {
        max-width: 1320px;
        padding-top: 2.1rem;
        padding-bottom: 7rem;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111a2c 0%, #0e1728 100%);
        border-right: 1px solid var(--line);
    }
    section[data-testid="stSidebar"] > div { padding-top: 1.5rem; }

    h1, h2, h3, p, label { color: var(--text); }
    h1, h2, h3 { font-family: 'Manrope', sans-serif; letter-spacing: -0.035em; }

    .brand-row {
        display: flex; align-items: center; gap: 0.7rem;
        padding: 0.4rem 0 1.6rem 0;
    }
    .brand-icon {
        width: 42px; height: 42px; border-radius: 14px;
        display: grid; place-items: center;
        color: #08131c; font-size: 1.35rem; font-weight: 800;
        background: linear-gradient(135deg, #75e8c9, #8fa8ff);
        box-shadow: 0 8px 28px rgba(104, 224, 194, 0.18);
    }
    .brand-name { color: #f3f7ff; font: 800 1.02rem 'Manrope', sans-serif; letter-spacing: .04em; }
    .brand-caption { color: var(--muted); font-size: .72rem; margin-top: .1rem; }

    .eyebrow {
        color: var(--accent); text-transform: uppercase; letter-spacing: .17em;
        font-size: .70rem; font-weight: 700; margin-bottom: .8rem;
    }
    .hero-title {
        font: 800 clamp(2.2rem, 4vw, 3.45rem)/1.08 'Manrope', sans-serif;
        color: #f4f7ff; letter-spacing: -.055em; margin: 0;
    }
    .hero-title span {
        background: linear-gradient(95deg, #77e9c8 5%, #91a8ff 92%);
        -webkit-background-clip: text; background-clip: text; color: transparent;
    }
    .hero-copy {
        color: #9eacc6; font-size: 1.02rem; line-height: 1.7;
        max-width: 720px; margin-top: .9rem; margin-bottom: 1.65rem;
    }
    .hero-chip {
        display: inline-flex; gap: .45rem; align-items: center;
        border: 1px solid rgba(104, 224, 194, .22);
        background: rgba(104, 224, 194, .07); color: #a8f1dd;
        padding: .34rem .68rem; border-radius: 99px;
        font-size: .72rem; font-weight: 600; margin-bottom: 1rem;
    }

    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(23, 34, 57, .92), rgba(17, 26, 44, .88));
        border: 1px solid var(--line); border-radius: 16px;
        padding: 1rem 1.05rem;
    }
    [data-testid="stMetricLabel"] { color: #98a7c2 !important; font-size: .75rem; }
    [data-testid="stMetricValue"] { color: #f0f5ff !important; font: 700 1.35rem 'Manrope', sans-serif; }

    .section-label {
        color: #aebbd2; text-transform: uppercase; letter-spacing: .13em;
        font-size: .70rem; font-weight: 700; margin: 1.5rem 0 .7rem 0;
    }
    .info-card {
        border: 1px solid var(--line); border-radius: 16px;
        padding: 1rem 1.1rem; background: rgba(18, 26, 45, .78);
    }
    .info-card-title { color: #eaf1ff; font-weight: 700; font-size: .9rem; margin-bottom: .25rem; }
    .info-card-copy { color: #98a8c4; font-size: .79rem; line-height: 1.55; }
    .status-dot {
        display: inline-block; width: 7px; height: 7px; border-radius: 50%;
        background: #68e0c2; box-shadow: 0 0 10px rgba(104,224,194,.65);
        margin-right: .4rem;
    }
    .muted { color: var(--muted); font-size: .78rem; }

    div.stButton > button {
        border-radius: 12px; border: 1px solid rgba(139, 160, 199, .20);
        background: rgba(24, 36, 59, .82); color: #dce7fa;
        padding: .62rem .8rem; font-weight: 600; text-align: left;
        transition: all .18s ease;
    }
    div.stButton > button:hover {
        border-color: rgba(104, 224, 194, .55); color: #ffffff;
        background: rgba(37, 58, 78, .92);
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(105deg, #63d9bb, #86a4ff);
        border: none; color: #08131c; font-weight: 800;
    }

    [data-testid="stChatMessage"] {
        background: rgba(18, 26, 45, .72);
        border: 1px solid var(--line); border-radius: 18px;
        padding: .95rem 1.05rem; margin-bottom: .85rem;
    }
    [data-testid="stChatMessage"] p { line-height: 1.68; }
    [data-testid="stChatInput"] textarea {
        background: #151f34 !important; color: #edf3ff !important;
    }
    [data-testid="stChatInput"] {
        border-color: rgba(122, 150, 197, .28) !important;
    }
    [data-testid="stExpander"] {
        background: rgba(17, 26, 44, .58);
        border: 1px solid var(--line); border-radius: 13px;
    }
    [data-testid="stAlert"] { border-radius: 14px; }
    hr { border-color: var(--line); }

    .welcome-box {
        border: 1px solid rgba(128, 151, 194, .18);
        background: linear-gradient(135deg, rgba(22, 34, 56, .88), rgba(16, 26, 43, .80));
        border-radius: 20px; padding: 1.25rem 1.35rem; margin: .7rem 0 1rem 0;
    }
    .welcome-title { color: #f0f5ff; font: 700 1.08rem 'Manrope', sans-serif; margin-bottom: .35rem; }
    .welcome-copy { color: #9eacc6; font-size: .86rem; line-height: 1.65; }
    .source-heading { color: #dfe9fb; font-size: .88rem; font-weight: 700; }
    .source-meta { color: #91a2c0; font-size: .74rem; }
    .footer-note { text-align: center; color: #657592; font-size: .72rem; padding: 1.4rem 0 .4rem 0; }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Reusable helpers
# -----------------------------------------------------------------------------
def get_store():
    """Keep one Chroma handle per Streamlit session."""
    if "_vector_store" not in st.session_state:
        st.session_state["_vector_store"] = open_vector_store()
    return st.session_state["_vector_store"]


def get_chain(top_k: int):
    """Build the LCEL chain once per session, rebuilding when top_k changes."""
    if (
        "_rag_chain" not in st.session_state
        or st.session_state.get("_rag_chain_top_k") != top_k
    ):
        store = get_store()
        retriever = create_retriever(vector_store=store, top_k=top_k)
        st.session_state["_rag_chain"] = build_rag_chain(retriever=retriever)
        st.session_state["_rag_chain_top_k"] = top_k
    return st.session_state["_rag_chain"]


def get_api_key_status() -> bool:
    try:
        return bool(get_google_api_key())
    except RuntimeError:
        return False


def source_title(metadata: dict[str, Any]) -> str:
    source = str(metadata.get("source") or metadata.get("title") or "Unknown source")
    if source.startswith(("http://", "https://")):
        return str(metadata.get("title") or source)
    return Path(source).name or source


def render_sources(documents: list[Any]) -> None:
    with st.expander(f"Retrieved sources · {len(documents)} passages", expanded=False):
        if not documents:
            st.info("No relevant passages were retrieved.")
            return

        for index, document in enumerate(documents, start=1):
            metadata = document.metadata or {}
            title = source_title(metadata)
            page = metadata.get("page")
            location = f"Page {page}" if page is not None else str(metadata.get("source_type", "Source"))

            st.markdown(
                f'<div class="source-heading">[Source {index}] {title}</div>'
                f'<div class="source-meta">{location}</div>',
                unsafe_allow_html=True,
            )
            source = metadata.get("source")
            if source:
                st.caption(str(source))
            st.write(document.page_content)
            if index < len(documents):
                st.markdown("<hr style='margin:.8rem 0; opacity:.35'>", unsafe_allow_html=True)


def render_message(message: dict[str, Any]) -> None:
    role = message.get("role", "assistant")
    avatar = "🧑‍💻" if role == "user" else "🧠"

    with st.chat_message(role, avatar=avatar):
        if message.get("error"):
            st.error(message["content"])
            if message.get("details"):
                with st.expander("Technical details"):
                    st.code(message["details"])
            return

        st.markdown(message.get("content", ""))
        if role == "assistant" and message.get("sources") is not None:
            render_sources(message.get("sources", []))
            context = message.get("context")
            if context:
                with st.expander("Inspect augmented context", expanded=False):
                    st.code(context, language="text")


# -----------------------------------------------------------------------------
# Session state
# -----------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand-row">
            <div class="brand-icon">R</div>
            <div>
                <div class="brand-name">RAG STUDIO</div>
                <div class="brand-caption">Technical knowledge assistant</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-label">Knowledge base</div>', unsafe_allow_html=True)
    store = None
    database_error = None
    try:
        store = get_store()
        vector_count = store._collection.count()
        st.markdown(
            f'<div class="info-card">'
            f'<div class="info-card-title"><span class="status-dot"></span>Vector database connected</div>'
            f'<div class="info-card-copy">Collection: {CHROMA_COLLECTION_NAME}</div>'
            f'<div style="font:800 1.75rem Manrope,sans-serif;color:#f1f6ff;margin-top:.55rem">{vector_count:,}</div>'
            f'<div class="info-card-copy">Indexed document chunks</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    except Exception as exc:  # Show a useful setup message instead of crashing the UI.
        database_error = exc
        st.error("Could not open the Chroma collection.")
        with st.expander("Technical details"):
            st.code(str(exc))

    st.markdown('<div class="section-label">Model configuration</div>', unsafe_allow_html=True)
    st.caption(f"**Embeddings**  \n{EMBEDDING_MODEL_NAME}")
    st.caption(f"**Vector dimensions**  \n{EMBEDDING_DIMENSIONS:,}")
    st.caption(f"**Generation**  \n{GENERATION_MODEL_NAME}")

    api_ready = get_api_key_status()
    if api_ready:
        st.success("Gemini API key loaded", icon="🔑")
    else:
        st.warning("Gemini API key missing. Check your .env file.", icon="⚠️")

    st.markdown('<div class="section-label">Search settings</div>', unsafe_allow_html=True)
    top_k = st.slider(
        "Retrieved passages",
        min_value=1,
        max_value=10,
        value=4,
        help="Number of document chunks retrieved from Chroma for each question.",
    )

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("＋  New conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_question = None
        st.rerun()

    st.markdown("<div class='footer-note'>Local app · Powered by LangChain + Chroma</div>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Main header
# -----------------------------------------------------------------------------
st.markdown('<div class="hero-chip">✦ &nbsp; RETRIEVAL-AUGMENTED GENERATION</div>', unsafe_allow_html=True)
st.markdown(
    '<h1 class="hero-title">Ask your docs.<br><span>Get grounded answers.</span></h1>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="hero-copy">اسأل مستنداتك التقنية واحصل على إجابات مدعومة بمقاطع حقيقية من قاعدة المعرفة، '
    'مع إمكانية مراجعة المصادر والـcontext الذي وصل إلى النموذج.</p>',
    unsafe_allow_html=True,
)

if store is not None:
    metric_cols = st.columns(4)
    metric_cols[0].metric("Indexed chunks", f"{vector_count:,}")
    metric_cols[1].metric("Embedding model", EMBEDDING_MODEL_NAME.replace("gemini-", ""))
    metric_cols[2].metric("Vector dimensions", f"{EMBEDDING_DIMENSIONS:,}")
    metric_cols[3].metric("Retrieved per query", str(top_k))

if database_error is not None:
    st.warning("The chat is disabled until the local Chroma database can be opened.")
elif not st.session_state.messages:
    st.markdown(
        """
        <div class="welcome-box">
            <div class="welcome-title">Your technical library is ready to explore.</div>
            <div class="welcome-copy">Try a question below. The assistant will retrieve relevant passages, build a grounded prompt, and return an answer with source references.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="section-label">Try asking</div>', unsafe_allow_html=True)
    samples = [
        "Why does the Transformer use self-attention instead of recurrence?",
        "What is the purpose of multi-head attention?",
        "How does the Transformer represent token positions?",
        "What does a LangChain retriever return?",
    ]
    sample_cols = st.columns(2)
    for index, sample in enumerate(samples):
        with sample_cols[index % 2]:
            if st.button(sample, key=f"sample_{index}", use_container_width=True):
                st.session_state.pending_question = sample
                st.rerun()

# Render conversation history.
for saved_message in st.session_state.messages:
    render_message(saved_message)

# Chat input stays in the main area and is pinned to the bottom by Streamlit.
user_prompt = st.chat_input("Ask a question about Python, Transformers, LangChain…")
question = user_prompt or st.session_state.pending_question
if question:
    st.session_state.pending_question = None
    st.session_state.messages.append({"role": "user", "content": question})
    render_message(st.session_state.messages[-1])

    if database_error is not None:
        st.error("Cannot answer because the vector database is unavailable.")
    elif not api_ready:
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": "Gemini API key is missing. Add GOOGLE_API_KEY or GEMINI_API_KEY to your project .env file, then restart the app.",
                "error": True,
            }
        )
        render_message(st.session_state.messages[-1])
    else:
        try:
            with st.status("Retrieving passages and generating an answer…", expanded=False) as status:
                chain = get_chain(top_k)
                result = chain.invoke({"question": question})
                status.update(label="Answer generated", state="complete", expanded=False)

            assistant_message = {
                "role": "assistant",
                "content": result.get("answer", "No answer was returned."),
                "sources": result.get("retrieved_documents", []),
                "context": result.get("context", ""),
            }
            st.session_state.messages.append(assistant_message)
            render_message(assistant_message)
        except Exception as exc:
            error_text = str(exc)
            friendly_message = (
                "The request could not be completed. Check your Gemini API quota, API key, "
                "network connection, and model configuration."
            )
            assistant_message = {
                "role": "assistant",
                "content": friendly_message,
                "error": True,
                "details": error_text,
            }
            st.session_state.messages.append(assistant_message)
            render_message(assistant_message)

st.markdown(
    '<div class="footer-note">Answers are generated from retrieved passages. Each question is processed independently; previous chat messages are not added to the model context.</div>',
    unsafe_allow_html=True,
)
