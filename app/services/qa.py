from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.models.conversation import Conversation, Message, MessageRole
from app.models.document import Document, DocumentChunk
from app.services.embeddings import embed_texts
from app.services.llm import LLMUnavailableError, answer_with_openai
from app.services.vector_store import RetrievedChunk, retrieve_chunks_with_context


def get_or_create_conversation(db: Session, document: Document, conversation_id: str | None) -> Conversation:
    if conversation_id:
        conversation = db.get(Conversation, conversation_id)
        if not conversation or conversation.document_id != document.id:
            raise ValueError("Conversation was not found for this document.")
        return conversation

    conversation = Conversation(document_id=document.id)
    db.add(conversation)
    db.commit()
    db.refresh(conversation)
    return conversation


def answer_question(
    db: Session,
    document: Document,
    conversation: Conversation,
    question: str,
) -> tuple[str, list[RetrievedChunk]]:
    settings = get_settings()
    history = db.scalars(
        select(Message)
        .where(Message.conversation_id == conversation.id)
        .order_by(Message.created_at)
    ).all()

    retrieval_query = _build_retrieval_query(question, history)
    query_vector = embed_texts([retrieval_query])[0]
    candidate_k = settings.retrieval_top_k * max(1, settings.retrieval_candidate_multiplier)
    retrieved = retrieve_chunks_with_context(
        db,
        document.id,
        query_vector,
        candidate_k,
        context_window=settings.retrieval_context_window,
        max_chunks=settings.max_context_chunks,
    )
    useful_chunks = _filter_context_chunks(
        retrieved,
        settings.min_retrieval_score,
        settings.retrieval_context_window,
        settings.max_context_chunks,
    )
    if not useful_chunks:
        useful_chunks = _fallback_context_chunks(db, document, retrieved, settings.max_context_chunks)

    db.add(Message(conversation_id=conversation.id, role=MessageRole.user, content=question))
    if not useful_chunks:
        answer = "I don't know based on this document."
    else:
        try:
            answer = answer_with_openai(question, history, useful_chunks)
        except LLMUnavailableError as exc:
            db.rollback()
            raise exc

    db.add(Message(conversation_id=conversation.id, role=MessageRole.assistant, content=answer))
    db.commit()
    return answer, useful_chunks


def _build_retrieval_query(question: str, history: list[Message]) -> str:
    recent = history[-6:]
    if not recent:
        return question
    history_text = "\n".join(f"{message.role.value}: {message.content}" for message in recent)
    return f"Conversation context:\n{history_text}\n\nCurrent question:\n{question}"


def _filter_context_chunks(
    chunks: list[RetrievedChunk],
    min_score: float,
    context_window: int,
    max_chunks: int,
) -> list[RetrievedChunk]:
    if not chunks:
        return []

    matched_vector_ids = {item.chunk.vector_id for item in chunks if item.score >= min_score}
    if not matched_vector_ids:
        return []

    useful: list[RetrievedChunk] = []
    for item in chunks:
        vector_id = item.chunk.vector_id
        is_match = vector_id in matched_vector_ids
        near_match = any(abs(vector_id - matched_id) <= context_window for matched_id in matched_vector_ids)
        if is_match or near_match:
            useful.append(item)
        if len(useful) >= max_chunks:
            break
    return useful


def _fallback_context_chunks(
    db: Session,
    document: Document,
    retrieved: list[RetrievedChunk],
    max_chunks: int,
) -> list[RetrievedChunk]:
    if document.chunks_count <= 0:
        return []

    if 0 < document.chunks_count <= max_chunks:
        scores = {item.chunk.vector_id: item.score for item in retrieved}
        chunks = db.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document.id)
            .order_by(DocumentChunk.vector_id)
            .limit(max_chunks)
        ).all()
        return [RetrievedChunk(chunk=chunk, score=scores.get(chunk.vector_id, 0.0)) for chunk in chunks]

    return retrieved[:max(1, min(3, max_chunks))]
