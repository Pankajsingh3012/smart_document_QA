from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.models.document import DocumentChunk


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: DocumentChunk
    score: float


def index_path(document_id: str) -> Path:
    return get_settings().faiss_dir / f"{document_id}.index"


def save_document_index(document_id: str, vectors: np.ndarray) -> None:
    if vectors.ndim != 2 or vectors.shape[0] == 0:
        raise ValueError("Cannot build FAISS index without vectors")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    path = index_path(document_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))


def delete_document_index(document_id: str) -> None:
    path = index_path(document_id)
    if path.exists():
        path.unlink()


def retrieve_chunks(db: Session, document_id: str, query_vector: np.ndarray, top_k: int) -> list[RetrievedChunk]:
    return retrieve_chunks_with_context(db, document_id, query_vector, top_k, context_window=0, max_chunks=top_k)


def retrieve_chunks_with_context(
    db: Session,
    document_id: str,
    query_vector: np.ndarray,
    top_k: int,
    context_window: int,
    max_chunks: int,
) -> list[RetrievedChunk]:
    path = index_path(document_id)
    if not path.exists():
        return []

    index = faiss.read_index(str(path))
    scores, vector_ids = index.search(query_vector.reshape(1, -1).astype("float32"), top_k)
    matches = [(int(vector_id), float(score)) for score, vector_id in zip(scores[0], vector_ids[0], strict=False) if vector_id >= 0]
    if not matches:
        return []

    score_by_vector_id = {vector_id: score for vector_id, score in matches}
    wanted_ids = set(score_by_vector_id)
    for vector_id, _score in matches:
        for offset in range(1, context_window + 1):
            wanted_ids.add(vector_id - offset)
            wanted_ids.add(vector_id + offset)

    chunks = db.scalars(
        select(DocumentChunk).where(
            DocumentChunk.document_id == document_id,
            DocumentChunk.vector_id.in_(wanted_ids),
        )
    ).all()
    by_vector_id = {chunk.vector_id: chunk for chunk in chunks}

    ordered_ids: list[int] = []
    for vector_id, _score in matches:
        for neighbor_id in range(vector_id - context_window, vector_id + context_window + 1):
            if neighbor_id in by_vector_id and neighbor_id not in ordered_ids:
                ordered_ids.append(neighbor_id)

    results = [
        RetrievedChunk(chunk=by_vector_id[vector_id], score=score_by_vector_id.get(vector_id, 0.0))
        for vector_id in ordered_ids[:max_chunks]
    ]
    return results
