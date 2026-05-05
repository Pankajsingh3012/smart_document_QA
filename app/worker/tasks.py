from pathlib import Path

from sqlalchemy import delete

from app.core.config import get_settings
from app.db.session import SessionLocal
from app.models.document import Document, DocumentChunk, DocumentStatus
from app.services.chunking import chunk_sections
from app.services.embeddings import embed_texts
from app.services.extraction import ExtractionError, extract_text
from app.services.vector_store import save_document_index
from app.worker.celery_app import celery_app


@celery_app.task(name="documents.process")
def process_document(document_id: str) -> None:
    settings = get_settings()
    db = SessionLocal()
    try:
        document = db.get(Document, document_id)
        if not document:
            return

        _mark(db, document, DocumentStatus.processing, 10)
        sections = extract_text(Path(document.storage_path))
        if not sections:
            raise ExtractionError("No extractable text was found in the document.")

        _mark(db, document, DocumentStatus.processing, 35)
        chunks = chunk_sections(sections, settings.chunk_words, settings.chunk_overlap_words)
        if not chunks:
            raise ExtractionError("No searchable chunks could be created from the document.")

        _mark(db, document, DocumentStatus.processing, 55)
        vectors = embed_texts([chunk.text for chunk in chunks])

        db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == document.id))
        for vector_id, chunk in enumerate(chunks):
            db.add(
                DocumentChunk(
                    document_id=document.id,
                    vector_id=vector_id,
                    page_number=chunk.page_number,
                    text=chunk.text,
                    token_count=chunk.token_count,
                )
            )
        document.chunks_count = len(chunks)
        db.commit()

        _mark(db, document, DocumentStatus.processing, 80)
        save_document_index(document.id, vectors)

        document.status = DocumentStatus.completed
        document.progress = 100
        document.error_message = None
        db.commit()
    except Exception as exc:
        db.rollback()
        document = db.get(Document, document_id)
        if document:
            document.status = DocumentStatus.failed
            document.progress = 100
            document.error_message = str(exc)[:2000]
            db.commit()
        raise
    finally:
        db.close()


def _mark(db, document: Document, status: DocumentStatus, progress: int) -> None:
    document.status = status
    document.progress = progress
    document.error_message = None
    db.commit()
