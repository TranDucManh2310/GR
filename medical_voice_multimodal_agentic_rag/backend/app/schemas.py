from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class SafetyCategory(str, Enum):
    normal = "normal"
    emergency = "emergency"
    diagnosis = "diagnosis"
    medication = "medication"
    phi = "phi"
    unclear = "unclear"


class ClinicalIntent(str, Enum):
    patient_education = "patient_education"
    guideline_lookup = "guideline_lookup"
    medication_information = "medication_information"
    differential_information = "differential_information"
    document_explanation = "document_explanation"
    imaging_report_explanation = "imaging_report_explanation"
    administrative = "administrative"
    unknown = "unknown"


class EvidenceStatus(str, Enum):
    grounded = "grounded"
    partially_grounded = "partially_grounded"
    insufficient_evidence = "insufficient_evidence"
    safety_response_only = "safety_response_only"


class SourceType(str, Enum):
    guideline = "guideline"
    article = "article"
    clinical_note = "clinical_note"
    patient_education = "patient_education"
    radiology_report = "radiology_report"
    local_policy = "local_policy"
    unknown = "unknown"


class ClinicalEntityType(str, Enum):
    symptom = "symptom"
    diagnosis = "diagnosis"
    medication = "medication"
    dosage = "dosage"
    procedure = "procedure"
    lab_test = "lab_test"
    body_part = "body_part"
    phi = "phi"


class ClinicalEntity(BaseModel):
    text: str
    entity_type: ClinicalEntityType
    normalized_text: str | None = None
    confidence: float | None = None


class SafetyFinding(BaseModel):
    category: SafetyCategory
    message: str
    reasons: list[str] = Field(default_factory=list)
    allow_retrieval: bool = True
    requires_clarification: bool = False


class Citation(BaseModel):
    source: str
    section: str | None = None
    page: int | None = None
    snippet: str | None = None
    source_type: SourceType = SourceType.unknown
    confidence: float | None = None


class GroundingCheck(BaseModel):
    status: EvidenceStatus
    supported_claims: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class QueryRewrite(BaseModel):
    """Structured output for the LLM query-rewrite step."""

    is_clear: bool = Field(
        description="True nếu câu hỏi đủ rõ để truy xuất; False nếu mơ hồ và cần hỏi lại người dùng."
    )
    rewritten_query: str = Field(
        default="",
        description="Câu hỏi đã viết lại thành tự chứa, rõ nghĩa, giữ nguyên thuật ngữ y khoa. Rỗng nếu không rõ.",
    )
    clarification: str = Field(
        default="",
        description="Câu hỏi làm rõ gửi cho người dùng khi is_clear=False.",
    )


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=8000)
    conversation_id: str | None = None
    source_filter: str | None = None
    user_role: str | None = Field(default=None, description="patient, clinician, caregiver, admin")
    locale: str = "vi-VN"


class ChatResponse(BaseModel):
    id: str | None = None
    answer: str
    safety_category: SafetyCategory
    clinical_intent: ClinicalIntent = ClinicalIntent.unknown
    evidence_status: EvidenceStatus = EvidenceStatus.insufficient_evidence
    safety: SafetyFinding | None = None
    grounding: GroundingCheck | None = None
    citations: list[Citation] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(default_factory=list)
    trace: dict[str, Any] = Field(default_factory=dict)


class MultimodalChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=8000)
    image_base64: str | None = None
    image_mime_type: str | None = None
    conversation_id: str | None = None
    source_filter: str | None = None
    user_role: str | None = None
    locale: str = "vi-VN"


class VisualAsset(BaseModel):
    id: str
    source: str
    mime_type: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    vector_count: int = 0
    created_at: str | None = None


class VisualSearchResult(VisualAsset):
    score: float
    max_score: float | None = None
    mean_score: float | None = None
    match_type: str = "image"


class VisualIndexResponse(BaseModel):
    status: str
    asset_id: str | None = None
    source: str | None = None
    vector_count: int = 0
    warnings: list[str] = Field(default_factory=list)


class VisualSearchResponse(BaseModel):
    status: str
    results: list[VisualSearchResult] = Field(default_factory=list)
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class TranscriptionResponse(BaseModel):
    text: str
    normalized_text: str | None = None
    english_text: str | None = None
    normalized_english_text: str | None = None
    confidence: float | None = None
    language: str | None = None
    source_language: str | None = None
    target_language: str = "en"
    clinical_entities: list[ClinicalEntity] = Field(default_factory=list)
    entities: list[ClinicalEntity] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class IngestResponse(BaseModel):
    document_id: str
    source_name: str | None = None
    status: str
    chunks_indexed: int = 0
    source_type: SourceType = SourceType.unknown
    warnings: list[str] = Field(default_factory=list)


class SessionEndRequest(BaseModel):
    conversation_id: str = Field(..., min_length=1, max_length=200)


class FeedbackRequest(BaseModel):
    cache_id: str
    is_like: bool


class EditCacheRequest(BaseModel):
    admin_token: str | None = None
    cache_id: str
    new_answer: str


class CacheRecord(BaseModel):
    id: str
    query: str
    source_filter: str | None = None
    response: ChatResponse
    likes: int = 0
    dislikes: int = 0


class CacheListResponse(BaseModel):
    cache: list[CacheRecord] = Field(default_factory=list)


class DocumentSource(BaseModel):
    id: str
    name: str
    source_type: SourceType = SourceType.unknown
    indexed: bool = False
    path: str | None = None


class DocumentListResponse(BaseModel):
    documents: list[DocumentSource] = Field(default_factory=list)


class DocumentDetailResponse(BaseModel):
    id: str
    source: str
    source_type: SourceType = SourceType.unknown
    parent_count: int = 0
    child_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentChunk(BaseModel):
    id: str
    parent_id: str
    document_id: str
    source: str
    source_type: SourceType = SourceType.unknown
    section: str | None = None
    page: int | None = None
    section_type: str | None = None
    clinical_tags: list[str] = Field(default_factory=list)
    has_table: bool = False
    has_dosage: bool = False
    chunk_role: str | None = None
    snippet: str | None = None
    content: str | None = None


class DocumentChunksResponse(BaseModel):
    document_id: str
    chunks: list[DocumentChunk] = Field(default_factory=list)


class DeleteDocumentResponse(BaseModel):
    status: str
    document_id: str
    deleted: bool
