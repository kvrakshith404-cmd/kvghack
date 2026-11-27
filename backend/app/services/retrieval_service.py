import math
import re
import uuid
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.services.embedding_service import embed_query

_STOPWORDS = {
    "the", "and", "for", "are", "but", "not", "you", "all", "can", "was", "one",
    "our", "out", "get", "has", "how", "what", "when", "where", "which", "why",
    "with", "from", "that", "this", "have", "will", "your", "more", "about", "into",
    "than", "then", "them", "these", "they", "some", "such", "also", "very", "just",
    "based", "using", "document", "documents", "file", "files", "uploaded", "answer",
}


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9_+#.-]{2,}", text.lower())
    return [t.strip(".-") for t in tokens if len(t.strip(".-")) >= 2 and t.strip(".-") not in _STOPWORDS]


def _extract_requested_pages(query: str) -> set[int]:
    pages: set[int] = set()
    for match in re.finditer(r"\b(?:page|pg|p\.?)\s*#?\s*(\d{1,3})\b", query, flags=re.IGNORECASE):
        p = int(match.group(1))
        if 1 <= p <= 500:
            pages.add(p)
    return pages


async def retrieve_relevant_chunks(
    db: Session,
    user_id: uuid.UUID,
    query: str,
    document_ids: list[uuid.UUID] | None = None,
    limit: int = 14,
) -> list[dict]:
    """Perform owner-scoped semantic search using pgvector cosine distance, with full-corpus BM25/IDF lexical fallback."""
    base_stmt = (
        select(DocumentChunk, Document.original_filename)
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(Document.user_id == user_id)
    )
    if document_ids:
        base_stmt = base_stmt.where(Document.id.in_(document_ids))

    try:
        query_vec = await embed_query(query)
        distance_expr = DocumentChunk.embedding.cosine_distance(query_vec)
        rows = db.execute(
            base_stmt.where(DocumentChunk.embedding.is_not(None))
            .order_by(distance_expr.asc())
            .limit(limit)
        ).all()

        if rows:
            results = []
            for chunk, doc_name in rows:
                results.append(
                    {
                        "document_id": str(chunk.document_id),
                        "document_name": doc_name,
                        "page_start": chunk.page_start,
                        "page_end": chunk.page_end,
                        "chunk_text": chunk.chunk_text,
                        "similarity": 0.85,
                    }
                )
            return results
    except Exception:
        pass

    # Full-corpus lexical fallback scanning up to 2,500 chunks across all 500 pages
    terms = list(dict.fromkeys(_tokenize(query)))
    requested_pages = _extract_requested_pages(query)
    candidate_rows = db.execute(
        base_stmt.order_by(DocumentChunk.document_id.asc(), DocumentChunk.chunk_index.asc()).limit(2500)
    ).all()
    if not candidate_rows:
        return []

    n_docs = len(candidate_rows)
    df: dict[str, int] = {}
    tokenized_chunks: list[list[str]] = []
    total_len = 0
    for chunk, _ in candidate_rows:
        toks = _tokenize(chunk.chunk_text)
        tokenized_chunks.append(toks)
        total_len += len(toks)
        tok_set = set(toks)
        for term in terms:
            if term in tok_set:
                df[term] = df.get(term, 0) + 1

    avg_dl = max(1.0, total_len / n_docs)
    k1, b = 1.4, 0.65

    scored = []
    for idx, (chunk, doc_name) in enumerate(candidate_rows):
        toks = tokenized_chunks[idx]
        dl = max(1, len(toks))
        lower_txt = chunk.chunk_text.lower()
        tf_map: dict[str, int] = {}
        for tok in toks:
            tf_map[tok] = tf_map.get(tok, 0) + 1

        score = 0.0
        for term in terms:
            tf = float(tf_map.get(term, 0))
            if tf == 0 and len(term) >= 4 and term in lower_txt:
                tf = 0.6
            if tf > 0:
                doc_freq = df.get(term, 1)
                idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
                score += idf * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avg_dl)))

        if requested_pages:
            for p in range(chunk.page_start, chunk.page_end + 1):
                if p in requested_pages:
                    score += 20.0
                    break

        if score > 0 or not terms:
            scored.append((score, chunk, doc_name))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [
        {
            "document_id": str(chunk.document_id),
            "document_name": doc_name,
            "page_start": chunk.page_start,
            "page_end": chunk.page_end,
            "chunk_text": chunk.chunk_text,
            "similarity": round(min(0.99, max(0.35, score / 8.0)), 2),
        }
        for score, chunk, doc_name in scored[:limit]
    ]


def load_owned_documents_and_chunks(
    db: Session,
    user_id: uuid.UUID,
    document_ids: list[uuid.UUID],
    max_chunks: int = 40,
) -> tuple[list[Document], list[dict]]:
    """Verify ownership of all requested documents and return stratified chunks spanning Page 1..Final Page."""
    from fastapi import status
    from app.core.exceptions import KnowflowException

    unique_ids = list(dict.fromkeys(document_ids))
    docs = list(
        db.scalars(
            select(Document).where(Document.id.in_(unique_ids), Document.user_id == user_id)
        ).all()
    )
    if len(docs) != len(unique_ids):
        raise KnowflowException(
            code="DOCUMENT_NOT_FOUND",
            message="One or more requested documents were not found or access is denied.",
            status_code=status.HTTP_404_NOT_FOUND,
        )

    pending = [d.original_filename for d in docs if d.processing_status in {"queued", "processing"}]
    if pending:
        raise KnowflowException(
            code="DOCUMENT_NOT_READY",
            message=f"Documents are still processing: {', '.join(pending)}.",
            status_code=status.HTTP_409_CONFLICT,
        )

    failed = [d.original_filename for d in docs if d.processing_status == "failed"]
    if failed:
        raise KnowflowException(
            code="DOCUMENT_PROCESSING_FAILED",
            message=f"Document processing failed for: {', '.join(failed)}.",
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        )

    doc_map = {d.id: d.original_filename for d in docs}
    per_doc_limit = max(4, max_chunks // max(1, len(docs)))
    selected_chunks: list[dict] = []

    for doc in docs:
        all_rows = list(
            db.scalars(
                select(DocumentChunk)
                .where(DocumentChunk.document_id == doc.id)
                .order_by(DocumentChunk.chunk_index.asc())
            ).all()
        )
        if len(all_rows) <= per_doc_limit:
            picked = all_rows
        else:
            picked_indices = {0, 1, len(all_rows) - 1}
            needed = max(0, per_doc_limit - len(picked_indices))
            span = max(1, len(all_rows) - 3)
            for k in range(needed):
                idx = min(len(all_rows) - 1, 2 + (k * span) // max(1, needed))
                picked_indices.add(idx)
            picked = [all_rows[i] for i in sorted(picked_indices)]

        for chunk in picked:
            selected_chunks.append(
                {
                    "document_id": str(doc.id),
                    "document_name": doc_map[doc.id],
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "chunk_text": chunk.chunk_text,
                    "chunk_index": chunk.chunk_index,
                    "token_count": chunk.token_count,
                }
            )

    if not selected_chunks:
        raise KnowflowException(
            code="DOCUMENT_NO_TEXT",
            message="No extractable text chunks were found in the selected documents.",
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        )

    return docs, selected_chunks[:max_chunks]
