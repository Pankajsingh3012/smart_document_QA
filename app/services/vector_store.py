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


def retrieve_chunks(db: Session, document_id: str, query_vector: np.ndarray, top_k: int) -> list[RetrievedChunk]:
    path = index_path(document_id)
    if not path.exists():
        return []

    index = faiss.read_index(str(path))
    scores, vector_ids = index.search(query_vector.reshape(1, -1).astype("float32"), top_k)
    wanted_ids = [int(vector_id) for vector_id in vector_ids[0] if vector_id >= 0]
    if not wanted_ids:
        return []

    chunks = db.scalars(
        select(DocumentChunk).where(
            DocumentChunk.document_id == document_id,
            DocumentChunk.vector_id.in_(wanted_ids),
        )
    ).all()
    by_vector_id = {chunk.vector_id: chunk for chunk in chunks}

    results: list[RetrievedChunk] = []
    for score, vector_id in zip(scores[0], vector_ids[0], strict=False):
        chunk = by_vector_id.get(int(vector_id))
        if chunk:
            results.append(RetrievedChunk(chunk=chunk, score=float(score)))
    return results
