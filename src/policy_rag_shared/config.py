from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    MILVUS_URI: str = "http://localhost:19530"
    MILVUS_COLLECTION: str = "policy_chunks"

    DASHSCOPE_API_KEY: str = ""
    QWEN_BASE_URL: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    QWEN_MODEL: str = "qwen-plus"

    EMBED_MODEL: str = "BAAI/bge-m3"
    RERANK_MODEL: str = "BAAI/bge-reranker-v2-m3"

    TOP_K: int = 5
    RETRIEVE_K: int = 50
    RRF_K: int = 60

    CHUNK_MAX_CHARS: int = 600
    CHUNK_MIN_CHARS: int = 50

    API_PORT: int = 8000
    CORS_ORIGINS: str = "http://localhost:5173"
    DEVICE: str = "auto"


settings = Settings()
