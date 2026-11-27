from typing import Literal, Optional
import uuid
from pydantic import BaseModel, ConfigDict, Field


class AskQuestionRequest(BaseModel):
    question: str = Field(min_length=2, max_length=4000)
    document_ids: list[uuid.UUID] = Field(default_factory=list)
    session_id: Optional[uuid.UUID] = None
    learning_depth: Literal["beginner", "intermediate", "deep"] = "beginner"
    selected_tool: str = Field(default="brief-description", max_length=64)

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "question": "How does hybrid retrieval mitigate lost-in-the-middle degradation?",
                "document_ids": [],
                "learning_depth": "intermediate",
                "selected_tool": "key-findings",
            }
        }
    )


class CitationExcerpt(BaseModel):
    document_id: str
    document_name: str
    page_start: int
    page_end: int
    excerpt: str
    similarity: float


class DataStructureUsedOut(BaseModel):
    name: str
    purpose: str
    operations: str


class CodeAnalysisOut(BaseModel):
    has_code: bool = False
    language: str = ""
    problem_statement: str = ""
    how_to_solve: list[str] = Field(default_factory=list)
    data_structures_used: list[DataStructureUsedOut] = Field(default_factory=list)
    complexity_summary: str = ""
    annotated_solution_code: str = ""


class ExecutionStepOut(BaseModel):
    step_order: int
    operation_verb: str
    label: str
    data_structure: str
    state_transition: str
    summary: str
    pages: str


class AskQuestionResponse(BaseModel):
    answer: str
    direct_evidence: list[str]
    ai_interpretations: list[str]
    sources: list[CitationExcerpt]
    evidence_coverage: str
    insufficient_evidence: bool
    code_analysis: Optional[CodeAnalysisOut] = None
    execution_steps: list[ExecutionStepOut] = Field(default_factory=list)
    session_id: Optional[uuid.UUID] = None
