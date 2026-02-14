import os
from typing import Dict, List, Tuple

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

from src.config import AppConfig
from src.retriever import retrieve


def _get_chat_model(cfg: AppConfig):
    xai_key = os.getenv("XAI_API_KEY", "").strip()
    if xai_key:
        try:
            from langchain_xai import ChatXAI

            return ChatXAI(
                model=cfg.models.xai_chat_model,
                api_key=xai_key,
                temperature=0.2,
            )
        except Exception:
            pass

    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=cfg.models.ollama_llm_model,
        base_url=cfg.models.ollama_base_url,
        temperature=0.2,
    )


def build_rag_chain(cfg: AppConfig) -> Runnable:
    llm = _get_chat_model(cfg)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "You are a careful RAG assistant.\n"
                    "Rules:\n"
                    "1) Use ONLY the provided context to answer.\n"
                    "2) If the context is insufficient, say you don't know and ask a clarifying question.\n"
                    "3) Cite sources as [source: <file_name>, page: <page>] when possible.\n"
                    "4) Be concise, but include important details.\n"
                ),
            ),
            (
                "system",
                (
                    "Few-shot example (style):\n"
                    "User: What is RAG?\n"
                    "Assistant: RAG retrieves relevant document chunks at question time and adds them to the prompt so the model answers with grounded context. "
                    "If context is missing, I should say I don't know.\n"
                ),
            ),
            ("system", "Conversation summary (may be empty):\n{conversation_summary}"),
            ("system", "Recent chat turns:\n{recent_chat}"),
            ("system", "Retrieved context:\n{context}"),
            ("human", "{question}"),
        ]
    )

    return prompt | llm | StrOutputParser()


def generate_answer(
    cfg: AppConfig,
    chain: Runnable,
    question: str,
    chat_messages: List[Dict],
    conversation_summary: str,
    ingested: bool,
) -> Tuple[str, List[Document], str]:
    recent_chat = _format_recent_chat(cfg, chat_messages)

    docs = retrieve(cfg, question=question, ingested=ingested)
    context = _format_context(docs)

    answer: str = chain.invoke(
        {
            "question": question,
            "conversation_summary": conversation_summary,
            "recent_chat": recent_chat,
            "context": context,
        }
    )
    new_summary = _maybe_update_summary(cfg, conversation_summary, chat_messages)

    return answer, docs, new_summary


def _format_context(docs: List[Document]) -> str:
    lines: List[str] = []
    for d in docs:
        meta = d.metadata or {}
        file_name = meta.get("file_name", "unknown")
        page = meta.get("page", None)
        page_str = str(page) if page is not None else "—"
        lines.append(f"[source: {file_name}, page: {page_str}]\n{d.page_content}")
    return "\n\n---\n\n".join(lines)


def _format_recent_chat(cfg: AppConfig, chat_messages: List[Dict]) -> str:
    n = cfg.memory.max_recent_messages
    recent = chat_messages[-n:] if len(chat_messages) > n else chat_messages

    parts: List[str] = []
    for m in recent:
        role = m.get("role", "user")
        content = m.get("content", "")
        parts.append(f"{role.upper()}: {content}")
    return "\n".join(parts)


def _maybe_update_summary(cfg: AppConfig, current_summary: str, chat_messages: List[Dict]) -> str:
    n = cfg.memory.summarize_every_n_assistant_messages
    assistant_count = sum(1 for m in chat_messages if m.get("role") == "assistant")
    if assistant_count == 0 or (assistant_count % n) != 0:
        return current_summary

    llm = _get_chat_model(cfg)

    summarizer_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "You are summarizing a RAG chat conversation for memory.\n"
                    "Goal: produce a compact summary that preserves:\n"
                    "- user goals and constraints\n"
                    "- important decisions\n"
                    "- definitions established\n"
                    "- unresolved questions\n"
                    "Do NOT include irrelevant filler.\n"
                ),
            ),
            ("system", "Existing summary (may be empty):\n{summary}"),
            ("human", "Conversation transcript:\n{transcript}\n\nWrite an updated summary:"),
        ]
    )

    transcript = _format_recent_chat(cfg, chat_messages)
    new_summary = (summarizer_prompt | llm | StrOutputParser()).invoke(
        {"summary": current_summary, "transcript": transcript}
    )
    return str(new_summary).strip()
