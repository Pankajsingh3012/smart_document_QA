from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    project_name: str = "Smart Document Q&A"
    environment: str = "local"

    database_url: str = "postgresql+psycopg://postgres:postgres@db:5432/smart_qa"
    redis_url: str = "redis://redis:6379/0"
    celery_broker_url: str = "redis://redis:6379/0"
    celery_result_backend: str = "redis://redis:6379/1"

    openai_api_key: str | None = None
    openai_model: str = "gpt-5.4-mini"
    sentence_transformer_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    upload_dir: Path = Path("data/uploads")
    faiss_dir: Path = Path("data/faiss")
    max_upload_mb: int = 25
    chunk_words: int = 360
    chunk_overlap_words: int = 70
    retrieval_top_k: int = 6
    min_retrieval_score: float = Field(default=0.2, ge=0.0, le=1.0)

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.faiss_dir.mkdir(parents=True, exist_ok=True)
    return settings
