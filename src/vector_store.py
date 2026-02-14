import shutil
from functools import lru_cache
import os
from pathlib import Path

from langchain_chroma import Chroma

from src.config import AppConfig
from src.utils import safe_mkdir

_COLLECTION_NAME = "rag_learn_demo"


def clear_vector_store_cache() -> None:
    _cached_embeddings.cache_clear()
    _cached_vector_store.cache_clear()


@lru_cache(maxsize=2)
def _cached_embeddings(
    ollama_base_url: str,
    ollama_embed_model: str,
    openai_key_present: bool,
) -> object:
    if openai_key_present:
        try:
            from langchain_openai import OpenAIEmbeddings

            return OpenAIEmbeddings()
        except Exception:
            pass

    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(model=ollama_embed_model, base_url=ollama_base_url)


@lru_cache(maxsize=2)
def _cached_vector_store(
    chroma_dir: str,
    ollama_base_url: str,
    ollama_embed_model: str,
    openai_key_present: bool,
) -> Chroma:
    safe_mkdir(Path(chroma_dir))
    embeddings = _cached_embeddings(ollama_base_url, ollama_embed_model, openai_key_present)
    return Chroma(
        collection_name=_COLLECTION_NAME,
        persist_directory=chroma_dir,
        embedding_function=embeddings,
    )


def get_or_create_vector_store(cfg: AppConfig) -> Chroma:
    openai_key_present = bool(os.getenv("OPENAI_API_KEY", "").strip())
    return _cached_vector_store(
        str(cfg.storage.chroma_dir),
        cfg.models.ollama_base_url,
        cfg.models.ollama_embed_model,
        openai_key_present,
    )


def reset_vector_store(cfg: AppConfig) -> None:
    if cfg.storage.chroma_dir.exists():
        shutil.rmtree(cfg.storage.chroma_dir, ignore_errors=True)
    clear_vector_store_cache()
