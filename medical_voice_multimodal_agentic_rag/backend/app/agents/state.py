from typing import Annotated, Any, TypedDict

from langgraph.graph.message import add_messages

from app.schemas import (
    Citation,
    ClinicalEntity,
    ClinicalIntent,
    EvidenceStatus,
    GroundingCheck,
    SafetyCategory,
    SafetyFinding,
)


class MedicalAgentState(TypedDict, total=False):
    query: str
    conversation_id: str | None
    source_filter: str | None
    user_role: str | None
    locale: str
    conversation_summary: str
    rewritten_query: str
    clarification_question: str
    chat_history: list[Any]
    safety_category: SafetyCategory
    safety: SafetyFinding
    clinical_intent: ClinicalIntent
    clinical_entities: list[ClinicalEntity]
    tool_calls: list[dict[str, Any]]
    tool_results: list[dict[str, Any]]
    retrieval_keys: set[str]
    agent_answers: list[dict[str, Any]]
    iteration_count: int
    tool_call_count: int
    retrieved_context: list[dict[str, Any]]
    citations: list[Citation]
    evidence_status: EvidenceStatus
    grounding: GroundingCheck
    follow_up_questions: list[str]
    answer: str
    trace: dict[str, Any]
    error: str
    messages: Annotated[list[Any], add_messages]
    context_summary: str
    final_answer: str
