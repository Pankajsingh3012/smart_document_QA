from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.models.conversation import Conversation, Message, MessageRole
from app.models.document import Document
from app.services.embeddings import embed_texts
from app.services.llm import LLMUnavailableError, answer_with_openai
from app.services.vector_store import RetrievedChunk, retrieve_chunks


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
    retrieved = retrieve_chunks(db, document.id, query_vector, settings.retrieval_top_k)
    useful_chunks = [item for item in retrieved if item.score >= settings.min_retrieval_score]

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
    recent = [message.content for message in history[-4:] if message.role == MessageRole.user]
    if not recent:
        return question
    return "\n".join([*recent, question])
