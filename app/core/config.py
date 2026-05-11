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
    pdf_vision_ocr_enabled: bool = True
    pdf_vision_ocr_model: str | None = None
    pdf_vision_ocr_dpi: int = 200
    pdf_vision_ocr_image_detail: str = "high"
    pdf_vision_ocr_min_text_chars: int = 40
    pdf_vision_ocr_max_pages: int = 25
    pdf_vision_ocr_max_output_tokens: int = 4000
    pdf_vision_ocr_request_retries: int = 2

    upload_dir: Path = Path("data/uploads")
    faiss_dir: Path = Path("data/faiss")
    max_upload_mb: int = 100
    chunk_words: int = 360
    chunk_overlap_words: int = 70
    retrieval_top_k: int = 6
    retrieval_candidate_multiplier: int = 4
    retrieval_context_window: int = 1
    max_context_chunks: int = 10
    min_retrieval_score: float = Field(default=0.2, ge=0.0, le=1.0)
    answer_backend: str = "dspy"
    dspy_model: str | None = None
    llm_max_output_tokens: int = 700
    opencode_api_key: str | None = None
    opencode_base_url: str = "https://opencode.ai/zen/go/v1"
    opencode_model: str = "deepseek-v4-flash"
    opencode_fallback_enabled: bool = True

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.faiss_dir.mkdir(parents=True, exist_ok=True)
    return settings
