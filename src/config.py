import os
from pathlib import Path

from pydantic import BaseModel, Field


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except Exception:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except Exception:
        return default


def _env_path(name: str, default: Path) -> Path:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    return Path(raw)


class StorageConfig(BaseModel):
    chroma_dir: Path = Field(default=Path("chroma_db"))
    upload_cache_dir: Path = Field(default=Path("uploads_cache"))


class ChunkingConfig(BaseModel):
    chunk_size: int = Field(default=800, ge=200, le=4000)
    chunk_overlap: int = Field(default=150, ge=0, le=1000)


class RetrievalConfig(BaseModel):
    k: int = Field(default=6, ge=1, le=20)
    fetch_k: int = Field(default=20, ge=6, le=100)
    score_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    lambda_mult: float = Field(default=0.5, ge=0.0, le=1.0)


class ModelConfig(BaseModel):
    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_llm_model: str = Field(default="llama3.2")
    ollama_embed_model: str = Field(default="nomic-embed-text")
    xai_chat_model: str = Field(default="grok-beta")


class UIConfig(BaseModel):
    snippet_max_chars: int = Field(default=800, ge=200, le=3000)


class MemoryConfig(BaseModel):
    max_recent_messages: int = Field(default=10, ge=2, le=50)
    summarize_every_n_assistant_messages: int = Field(default=3, ge=1, le=10)


class AppConfig(BaseModel):
    storage: StorageConfig = Field(default_factory=StorageConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    models: ModelConfig = Field(default_factory=ModelConfig)
    ui: UIConfig = Field(default_factory=UIConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)


def load_config() -> AppConfig:
    cfg = AppConfig()

    cfg.storage.chroma_dir = _env_path("CHROMA_DIR", cfg.storage.chroma_dir)
    cfg.storage.upload_cache_dir = _env_path("UPLOAD_CACHE_DIR", cfg.storage.upload_cache_dir)

    cfg.chunking.chunk_size = _env_int("CHUNK_SIZE", cfg.chunking.chunk_size)
    cfg.chunking.chunk_overlap = _env_int("CHUNK_OVERLAP", cfg.chunking.chunk_overlap)

    cfg.retrieval.k = _env_int("RETRIEVAL_K", cfg.retrieval.k)
    cfg.retrieval.fetch_k = _env_int("RETRIEVAL_FETCH_K", cfg.retrieval.fetch_k)
    cfg.retrieval.score_threshold = _env_float(
        "RETRIEVAL_SCORE_THRESHOLD", cfg.retrieval.score_threshold
    )
    cfg.retrieval.lambda_mult = _env_float("RETRIEVAL_LAMBDA_MULT", cfg.retrieval.lambda_mult)

    cfg.ui.snippet_max_chars = _env_int("SNIPPET_MAX_CHARS", cfg.ui.snippet_max_chars)

    cfg.memory.max_recent_messages = _env_int(
        "MAX_RECENT_MESSAGES", cfg.memory.max_recent_messages
    )
    cfg.memory.summarize_every_n_assistant_messages = _env_int(
        "SUMMARIZE_EVERY_N_ASSISTANT_MESSAGES",
        cfg.memory.summarize_every_n_assistant_messages,
    )

    cfg.models.ollama_base_url = os.getenv("OLLAMA_BASE_URL", cfg.models.ollama_base_url)
    cfg.models.ollama_llm_model = os.getenv("OLLAMA_LLM_MODEL", cfg.models.ollama_llm_model)
    cfg.models.ollama_embed_model = os.getenv("OLLAMA_EMBED_MODEL", cfg.models.ollama_embed_model)
    cfg.models.xai_chat_model = os.getenv("XAI_CHAT_MODEL", cfg.models.xai_chat_model)

    return AppConfig.model_validate(cfg.model_dump())
