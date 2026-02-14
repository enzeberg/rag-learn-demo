import os

from langchain_core.embeddings import Embeddings

from src.config import AppConfig


def get_embeddings(cfg: AppConfig) -> Embeddings:
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if openai_key:
        try:
            from langchain_openai import OpenAIEmbeddings

            return OpenAIEmbeddings()
        except Exception:
            pass

    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(
        model=cfg.models.ollama_embed_model,
        base_url=cfg.models.ollama_base_url,
    )
