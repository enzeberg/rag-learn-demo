from typing import List, Tuple

from langchain_core.documents import Document

from src.config import AppConfig
from src.vector_store import get_or_create_vector_store


def retrieve(cfg: AppConfig, question: str, ingested: bool) -> List[Document]:
    if not ingested:
        return []

    vs = get_or_create_vector_store(cfg)

    k = cfg.retrieval.k
    threshold = cfg.retrieval.score_threshold

    scored: List[Tuple[Document, float]] = vs.similarity_search_with_relevance_scores(
        question,
        k=cfg.retrieval.fetch_k,
    )

    strong_docs: List[Document] = []
    seen_keys = set()

    for doc, score in scored:
        if score < threshold:
            continue

        doc.metadata = doc.metadata or {}
        doc.metadata["relevance_score"] = float(score)

        key = _doc_identity_key(doc)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        strong_docs.append(doc)

        if len(strong_docs) >= k:
            break

    if len(strong_docs) >= k:
        return strong_docs[:k]

    remaining = k - len(strong_docs)
    mmr_docs = vs.max_marginal_relevance_search(
        question,
        k=max(remaining, 1),
        fetch_k=cfg.retrieval.fetch_k,
        lambda_mult=cfg.retrieval.lambda_mult,
    )

    for d in mmr_docs:
        key = _doc_identity_key(d)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        strong_docs.append(d)
        if len(strong_docs) >= k:
            break

    return strong_docs[:k]


def _doc_identity_key(doc: Document) -> str:
    meta = doc.metadata or {}
    return f'{meta.get("file_name","")}::{meta.get("page","")}::{meta.get("chunk_index","")}'
