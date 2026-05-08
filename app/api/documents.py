import re
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.session import get_db
from app.models.document import Document, DocumentStatus
from app.schemas.documents import DocumentRead, DocumentStatusRead, QuestionRequest, QuestionResponse, SourceChunk
from app.services.llm import LLMUnavailableError
from app.services.qa import answer_question, get_or_create_conversation
from app.services.vector_store import delete_document_index
from app.worker.tasks import process_document

router = APIRouter(prefix="/documents", tags=["documents"])

SUPPORTED_EXTENSIONS = {".pdf", ".docx"}


@router.post("", response_model=DocumentRead, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(file: UploadFile = File(...), db: Session = Depends(get_db)) -> Document:
    settings = get_settings()
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Only PDF and DOCX uploads are supported.")

    content = await file.read()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(status_code=413, detail=f"Upload exceeds {settings.max_upload_mb} MB.")

    safe_name = _safe_filename(file.filename or f"document{suffix}")
    document_id = str(uuid.uuid4())
    storage_path = settings.upload_dir / f"{document_id}_{safe_name}"
    storage_path.write_bytes(content)

    document = Document(
        id=document_id,
        filename=safe_name,
        content_type=file.content_type or "application/octet-stream",
        storage_path=str(storage_path),
        status=DocumentStatus.queued,
        progress=0,
    )
    db.add(document)
    db.commit()
    db.refresh(document)

    try:
        task = process_document.delay(document.id)
    except Exception as exc:
        document.status = DocumentStatus.failed
        document.progress = 100
        document.error_message = f"Could not enqueue processing task: {exc}"
        db.commit()
        raise HTTPException(status_code=503, detail="Document processing queue is unavailable.") from exc

    document.task_id = task.id
    db.commit()
    db.refresh(document)
    return document


@router.get("", response_model=list[DocumentRead])
def list_documents(db: Session = Depends(get_db)) -> list[Document]:
    return list(db.scalars(select(Document).order_by(Document.created_at.desc())).all())


@router.get("/{document_id}", response_model=DocumentRead)
def get_document(document_id: str, db: Session = Depends(get_db)) -> Document:
    return _get_document_or_404(db, document_id)


@router.get("/{document_id}/status", response_model=DocumentStatusRead)
def get_document_status(document_id: str, db: Session = Depends(get_db)) -> Document:
    return _get_document_or_404(db, document_id)


@router.delete("/{document_id}")
def delete_document(document_id: str, db: Session = Depends(get_db)) -> dict[str, bool]:
    document = _get_document_or_404(db, document_id)
    if document.status in {DocumentStatus.queued, DocumentStatus.processing}:
        raise HTTPException(
            status_code=409,
            detail=f"Document is {document.status.value}; delete it after processing finishes.",
        )

    storage_path = Path(document.storage_path)
    db.delete(document)
    db.commit()

    _delete_uploaded_file(storage_path)
    delete_document_index(document_id)
    return {"deleted": True}


@router.post("/{document_id}/questions", response_model=QuestionResponse)
def ask_question(document_id: str, payload: QuestionRequest, db: Session = Depends(get_db)) -> QuestionResponse:
    document = _get_document_or_404(db, document_id)
    if document.status != DocumentStatus.completed:
        raise HTTPException(
            status_code=409,
            detail=f"Document is {document.status.value}; wait until processing is completed.",
        )

    try:
        conversation = get_or_create_conversation(db, document, payload.conversation_id)
        answer, sources = answer_question(db, document, conversation, payload.question)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except LLMUnavailableError as exc:
        raise HTTPException(status_code=503, detail=f"LLM unavailable: {exc}") from exc

    return QuestionResponse(
        answer=answer,
        conversation_id=conversation.id,
        sources=[
            SourceChunk(
                chunk_id=item.chunk.id,
                page_number=item.chunk.page_number,
                score=item.score,
                preview=_preview(item.chunk.text),
            )
            for item in sources
        ],
    )


def _get_document_or_404(db: Session, document_id: str) -> Document:
    document = db.get(Document, document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")
    return document


def _safe_filename(filename: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", filename).strip("._")
    return value or "document"


def _delete_uploaded_file(storage_path: Path) -> None:
    try:
        resolved_upload_dir = get_settings().upload_dir.resolve()
        resolved_path = storage_path.resolve()
    except OSError:
        return

    if not resolved_path.is_relative_to(resolved_upload_dir):
        return
    if resolved_path.is_file():
        resolved_path.unlink()


def _preview(text: str) -> str:
    normalized = " ".join(text.split())
    return normalized[:280] + ("..." if len(normalized) > 280 else "")
