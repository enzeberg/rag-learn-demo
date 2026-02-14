import shutil
from typing import Dict, List
import hashlib
import time

import streamlit as st
from dotenv import load_dotenv
from langchain_core.documents import Document

from src.config import AppConfig, load_config
from src.document_loader import (
    load_documents_from_data_dir,
    load_documents_from_uploads,
    split_documents,
)
from src.rag_chain import build_rag_chain, generate_answer
from src.utils import (
    format_doc_source_line,
    highlight_snippet,
    safe_mkdir,
    streamlit_global_css,
)
from src.vector_store import clear_vector_store_cache, get_or_create_vector_store, reset_vector_store


def _init_session_state(cfg: AppConfig) -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "summary" not in st.session_state:
        st.session_state.summary = ""
    if "ingested" not in st.session_state:
        st.session_state.ingested = False
    if "last_sources" not in st.session_state:
        st.session_state.last_sources = []
    if "cfg" not in st.session_state:
        st.session_state.cfg = cfg
    if "last_ingest_signature" not in st.session_state:
        st.session_state.last_ingest_signature = ""


def _render_sources(question: str, docs: List[Document], cfg: AppConfig) -> None:
    if not docs:
        st.info("No sources retrieved. Try ingesting documents or lowering the score threshold.")
        return

    st.markdown("### Sources")
    for i, d in enumerate(docs, start=1):
        meta = d.metadata or {}
        source_line = format_doc_source_line(meta)
        score = meta.get("relevance_score")
        score_str = f"{score:.3f}" if isinstance(score, (float, int)) else "—"

        with st.container(border=True):
            st.markdown(f"**{i}. {source_line}**")
            st.caption(f"Relevance score: {score_str}    |    Chunk chars: {len(d.page_content)}")

            snippet = highlight_snippet(
                text=d.page_content,
                query=question,
                max_chars=cfg.ui.snippet_max_chars,
            )
            st.markdown(snippet)


def _ingest_flow(cfg: AppConfig) -> None:
    st.sidebar.markdown("## Document Ingestion")

    uploaded_files = st.sidebar.file_uploader(
        "Upload documents (PDF, TXT, MD)",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    ingest_clicked = st.sidebar.button("Ingest Documents", type="primary", use_container_width=True)
    clear_clicked = st.sidebar.button("Clear Vector Store", use_container_width=True)
    reset_clicked = st.sidebar.button("Reset Everything", use_container_width=True)

    if clear_clicked:
        reset_vector_store(cfg)
        st.session_state.ingested = False
        st.session_state.last_sources = []
        st.session_state.last_ingest_signature = ""
        clear_vector_store_cache()
        st.sidebar.success("Vector store cleared.")

    if reset_clicked:
        reset_vector_store(cfg)
        if cfg.storage.upload_cache_dir.exists():
            shutil.rmtree(cfg.storage.upload_cache_dir, ignore_errors=True)

        st.session_state.messages = []
        st.session_state.summary = ""
        st.session_state.ingested = False
        st.session_state.last_sources = []
        st.session_state.last_ingest_signature = ""
        clear_vector_store_cache()
        st.sidebar.success("Reset complete.")

    if not ingest_clicked:
        return

    safe_mkdir(cfg.storage.upload_cache_dir)

    progress = st.sidebar.progress(0, text="Starting ingestion...")
    try:
        progress.progress(5, text="Loading sample documents from /data ...")
        base_docs = load_documents_from_data_dir(cfg)

        progress.progress(20, text="Loading uploaded documents ...")
        upload_docs = load_documents_from_uploads(cfg, uploaded_files or [])

        all_docs = base_docs + upload_docs
        if not all_docs:
            st.sidebar.warning("No documents found to ingest.")
            return

        sig_parts = []
        for d in all_docs:
            meta = d.metadata or {}
            sig_parts.append(f"{meta.get('file_name','')}::{meta.get('page','')}::{len(d.page_content)}")
        ingest_signature = hashlib.sha256("|".join(sig_parts).encode("utf-8")).hexdigest()
        if st.session_state.last_ingest_signature == ingest_signature and st.session_state.ingested:
            st.sidebar.info("Same documents already ingested. Skipping.")
            return

        progress.progress(45, text="Splitting into chunks ...")
        chunks = split_documents(cfg, all_docs)
        if not chunks:
            st.sidebar.warning("Chunking produced zero chunks.")
            return

        progress.progress(70, text="Embedding + writing to Chroma (persistent) ...")
        vs = get_or_create_vector_store(cfg)
        ids = [str((c.metadata or {}).get("chunk_id", "")) for c in chunks]
        if all(ids):
            vs.add_documents(chunks, ids=ids)
        else:
            vs.add_documents(chunks)

        progress.progress(100, text="Done.")
        st.session_state.ingested = True
        st.session_state.last_ingest_signature = ingest_signature
        st.sidebar.success(f"Ingested {len(all_docs)} docs into {len(chunks)} chunks.")
    except Exception as e:
        st.sidebar.error(f"Ingestion failed: {e}")
    finally:
        progress.empty()


@st.cache_resource(show_spinner=False)
def _cached_chain(cfg_dump: Dict) -> object:
    cfg = AppConfig.model_validate(cfg_dump)
    return build_rag_chain(cfg)


def main() -> None:
    load_dotenv()
    cfg = load_config()

    st.set_page_config(page_title="rag-learn-demo", page_icon="🧠", layout="wide")
    st.markdown(streamlit_global_css(), unsafe_allow_html=True)

    _init_session_state(cfg)
    _ingest_flow(cfg)

    st.title("rag-learn-demo")
    st.caption("LangChain + Chroma (persistent) + Streamlit + Ollama (local) — optional xAI/OpenAI fallback")

    if not st.session_state.ingested:
        st.info("Click **Ingest Documents** in the sidebar to build the local vector store.")

    chain = _cached_chain(cfg.model_dump())

    for m in st.session_state.messages:
        with st.chat_message(m["role"], avatar=m.get("avatar")):
            st.markdown(m["content"])

    user_question = st.chat_input("Ask a question about your documents...")
    if not user_question:
        return

    st.session_state.messages.append({"role": "user", "content": user_question, "avatar": "🙂"})
    with st.chat_message("user", avatar="🙂"):
        st.markdown(user_question)

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Thinking with retrieved context..."):
            try:
                t0 = time.perf_counter()
                answer, sources, new_summary = generate_answer(
                    cfg=cfg,
                    chain=chain,
                    question=user_question,
                    chat_messages=st.session_state.messages,
                    conversation_summary=st.session_state.summary,
                    ingested=st.session_state.ingested,
                )
                dt_ms = (time.perf_counter() - t0) * 1000.0
            except Exception as e:
                st.error(f"Generation failed: {e}")
                return

        st.markdown(answer)
        st.caption(f"Retrieved {len(sources)} chunks | End-to-end: {dt_ms:.0f} ms")

        st.session_state.messages.append({"role": "assistant", "content": answer, "avatar": "🤖"})
        st.session_state.summary = new_summary
        st.session_state.last_sources = sources

        _render_sources(user_question, sources, cfg)


if __name__ == "__main__":
    main()
