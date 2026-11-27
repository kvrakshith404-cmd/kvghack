import asyncio
import uuid
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ai.gemini_provider import get_ai_provider
from app.ai.prompts import BASE_SAFETY_PREAMBLE, depth_instruction, format_untrusted_chunks
from app.models.document import Document, DocumentPage
from app.models.knowledge import KnowledgeTopic
from app.schemas.analysis import SkimmedTopicItem, TopicSkimmingResponse
from app.services.retrieval_service import load_owned_documents_and_chunks
from app.services.session_service import get_owned_session


class _TopicBatchOutput(BaseModel):
    topics: list[SkimmedTopicItem] = Field(default_factory=list)


class _TopicMergeOutput(BaseModel):
    topics: list[SkimmedTopicItem] = Field(default_factory=list)
    recommended_sequence: list[str] = Field(default_factory=list)


async def generate_topic_skimming(
    db: Session,
    user_id: uuid.UUID,
    document_ids: list[uuid.UUID],
    session_id: uuid.UUID | None,
    learning_depth: str,
) -> TopicSkimmingResponse:
    if session_id:
        get_owned_session(db, session_id, user_id)

    docs, _ = load_owned_documents_and_chunks(db, user_id, document_ids, max_chunks=40)

    # Load ordered document pages so large multi-page documents (up to 500 pp) get full-span coverage
    pages = list(
        db.execute(
            select(DocumentPage, Document.original_filename)
            .join(Document, Document.id == DocumentPage.document_id)
            .where(Document.id.in_([d.id for d in docs]), Document.user_id == user_id)
            .order_by(Document.uploaded_at.asc(), DocumentPage.page_number.asc())
        ).all()
    )

    total_pages = sum(int(d.total_pages or 0) for d in docs) or len(pages)
    max_pages_for_skimming = 40
    if len(pages) <= max_pages_for_skimming:
        analyzed_pages = pages
    else:
        indices = {0, 1, 2, len(pages) - 2, len(pages) - 1}
        needed = max_pages_for_skimming - len(indices)
        span = max(1, len(pages) - 5)
        for k in range(needed):
            idx = min(len(pages) - 3, 3 + (k * span) // max(1, needed))
            indices.add(idx)
        analyzed_pages = [pages[i] for i in sorted(indices)]

    pages_analyzed_count = len(analyzed_pages)

    provider = get_ai_provider()
    batch_size = 10
    batches = [analyzed_pages[start : start + batch_size] for start in range(0, len(analyzed_pages), batch_size)]

    async def _process_batch(batch):
        batch_chunks = [
            {
                "document_id": str(page.document_id),
                "document_name": doc_name,
                "page_start": page.page_number,
                "page_end": page.page_number,
                "chunk_text": page.extracted_text[:3500],
            }
            for page, doc_name in batch
        ]
        total_words_in_batch = sum(len((page.extracted_text or "").split()) for page, _ in batch)
        prompt = (
            f"Analyze these document pages for Smart Topic Skimming.\n"
            f"{depth_instruction(learning_depth)}\n"
            "Extract the primary topics, subtopics, exact page_start and page_end within the provided pages, "
            "importance (0.0-1.0), reading_priority (High/Medium/Low), estimated_reading_time_minutes "
            "(assuming 200 words/minute reading speed), and related_topics.\n\n"
            f"Batch word count: ~{total_words_in_batch} words.\n"
            f"Source Pages:\n{format_untrusted_chunks(batch_chunks)}"
        )
        batch_result, _ = await provider.generate_structured_output(
            prompt=prompt,
            schema=_TopicBatchOutput,
            system_instruction=BASE_SAFETY_PREAMBLE,
        )
        return batch_result, total_words_in_batch

    batch_outputs = await asyncio.gather(*(_process_batch(b) for b in batches))
    intermediate_topics: list[SkimmedTopicItem] = []
    batch_word_counts: dict[str, int] = {}

    for batch_result, total_words_in_batch in batch_outputs:
        for item in batch_result.topics:
            key = item.topic_name.strip().lower()
            batch_word_counts[key] = batch_word_counts.get(key, 0) + max(
                200, total_words_in_batch // max(1, len(batch_result.topics))
            )
            intermediate_topics.append(item)

    # Stage 2: Merge and deduplicate overlapping topics across batches
    if len(batches) <= 1 and intermediate_topics:
        merged_topics = intermediate_topics
        recommended_seq = [
            t.topic_name for t in sorted(merged_topics, key=lambda x: x.importance, reverse=True)
        ]
    else:
        serialized = [t.model_dump() for t in intermediate_topics]
        merge_prompt = (
            f"Merge and deduplicate the following intermediate topics extracted across {pages_analyzed_count} stratified pages of a {total_pages}-page corpus. "
            f"Combine overlapping concepts, preserve accurate page ranges, assign reading_priority (High/Medium/Low), "
            f"and provide a recommended_sequence of topic names for optimal comprehension.\n\n"
            f"Intermediate Topics JSON:\n{serialized}"
        )
        merged_out, _ = await provider.generate_structured_output(
            prompt=merge_prompt,
            schema=_TopicMergeOutput,
            system_instruction=BASE_SAFETY_PREAMBLE,
        )
        merged_topics = merged_out.topics
        recommended_seq = merged_out.recommended_sequence or [t.topic_name for t in merged_topics]

    # Normalize 200 WPM reading time estimates & persist KnowledgeTopic records
    final_topics: list[SkimmedTopicItem] = []
    for item in merged_topics:
        approx_words = batch_word_counts.get(item.topic_name.strip().lower(), 600)
        est_minutes = max(1, item.estimated_reading_time_minutes or round(approx_words / 200))
        normalized = SkimmedTopicItem(
            topic_name=item.topic_name,
            description=item.description,
            subtopics=item.subtopics,
            page_start=max(1, item.page_start),
            page_end=max(max(1, item.page_start), item.page_end),
            importance=round(min(1.0, max(0.0, item.importance)), 2),
            reading_priority=item.reading_priority,
            estimated_reading_time_minutes=est_minutes,
            related_topics=item.related_topics,
        )
        final_topics.append(normalized)
        db.add(
            KnowledgeTopic(
                user_id=user_id,
                session_id=session_id,
                topic_name=normalized.topic_name[:255],
                description=normalized.description,
                importance=normalized.importance,
                priority=normalized.reading_priority,
                page_start=normalized.page_start,
                page_end=normalized.page_end,
                estimated_reading_time=normalized.estimated_reading_time_minutes,
                subtopics_json=normalized.subtopics,
                related_topics_json=normalized.related_topics,
            )
        )

    db.commit()

    coverage_note = (
        f"Analyzed all {pages_analyzed_count} of {total_pages} pages."
        if pages_analyzed_count >= total_pages
        else f"Full-span stratified coverage: sampled {pages_analyzed_count} key pages across all {total_pages} pages."
    )

    return TopicSkimmingResponse(
        topics=final_topics,
        recommended_sequence=recommended_seq,
        reading_assumption_wpm=200,
        pages_analyzed=pages_analyzed_count,
        total_pages=total_pages,
        coverage_note=coverage_note,
    )
