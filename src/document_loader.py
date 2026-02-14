from pathlib import Path
from typing import Iterable, List, Sequence

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import AppConfig


def load_documents_from_data_dir(cfg: AppConfig) -> List[Document]:
    data_dir = Path("data")
    if not data_dir.exists():
        return []

    docs: List[Document] = []
    for p in sorted(data_dir.glob("*")):
        if p.suffix.lower() == ".pdf":
            docs.extend(_load_pdf(p))
        elif p.suffix.lower() in {".txt", ".md"}:
            docs.extend(_load_text(p))

    return [_normalize_metadata(d, source_path=None) for d in docs]


def load_documents_from_uploads(
    cfg: AppConfig,
    uploaded_files: Sequence[st.runtime.uploaded_file_manager.UploadedFile],
) -> List[Document]:
    if not uploaded_files:
        return []

    docs: List[Document] = []
    for uf in uploaded_files:
        suffix = Path(uf.name).suffix.lower()
        if suffix not in {".pdf", ".txt", ".md"}:
            continue

        cached_path = cfg.storage.upload_cache_dir / uf.name
        cached_path.write_bytes(uf.getvalue())

        if suffix == ".pdf":
            docs.extend(_load_pdf(cached_path))
        else:
            docs.extend(_load_text(cached_path))

    return [_normalize_metadata(d, source_path=str(cfg.storage.upload_cache_dir)) for d in docs]


def _load_pdf(path: Path) -> List[Document]:
    loader = PyPDFLoader(str(path))
    docs = loader.load()
    for d in docs:
        d.metadata = d.metadata or {}
        d.metadata["file_name"] = path.name
        d.metadata["source"] = str(path)
    return docs


def _load_text(path: Path) -> List[Document]:
    loader = TextLoader(str(path), encoding="utf-8")
    docs = loader.load()
    for d in docs:
        d.metadata = d.metadata or {}
        d.metadata["file_name"] = path.name
        d.metadata["source"] = str(path)
    return docs


def _normalize_metadata(doc: Document, source_path: str | None) -> Document:
    meta = dict(doc.metadata or {})
    if "file_name" not in meta and "source" in meta:
        meta["file_name"] = Path(str(meta["source"])).name
    if "source" not in meta and meta.get("file_name"):
        meta["source"] = meta["file_name"]
    if source_path:
        meta["ingest_root"] = source_path
    doc.metadata = meta
    return doc


def split_documents(cfg: AppConfig, docs: Iterable[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.chunking.chunk_size,
        chunk_overlap=cfg.chunking.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(list(docs))
    for i, c in enumerate(chunks):
        c.metadata = c.metadata or {}
        c.metadata["chunk_index"] = i
        c.metadata["chunk_id"] = _stable_chunk_id(c)
    return chunks


def _stable_chunk_id(doc: Document) -> str:
    meta = doc.metadata or {}
    file_name = str(meta.get("file_name", ""))
    page = str(meta.get("page", ""))
    chunk_index = str(meta.get("chunk_index", ""))
    return f"{file_name}::{page}::{chunk_index}"
