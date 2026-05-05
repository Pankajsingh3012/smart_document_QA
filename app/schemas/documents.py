from datetime import datetime

from pydantic import BaseModel, Field

from app.models.document import DocumentStatus


class DocumentRead(BaseModel):
    id: str
    filename: str
    content_type: str
    status: DocumentStatus
    progress: int
    error_message: str | None
    chunks_count: int
    task_id: str | None
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class DocumentStatusRead(BaseModel):
    id: str
    status: DocumentStatus
    progress: int
    error_message: str | None
    chunks_count: int

    model_config = {"from_attributes": True}


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = None


class SourceChunk(BaseModel):
    chunk_id: int
    page_number: int | None
    score: float
    preview: str


class QuestionResponse(BaseModel):
    answer: str
    conversation_id: str
    sources: list[SourceChunk]
