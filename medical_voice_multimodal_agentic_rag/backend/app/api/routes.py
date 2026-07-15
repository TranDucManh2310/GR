import base64
import hmac
import hashlib
import json
from pathlib import Path

from fastapi import APIRouter, File, Form, Header, HTTPException, Query, Response, UploadFile

from app.agents.guardrails import assess_medical_safety
from app.agents.graph import build_medical_agent
from app.config import get_settings
from app.schemas import (
    CacheListResponse,
    ChatRequest,
    ChatResponse,
    DeleteDocumentResponse,
    DocumentChunksResponse,
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentChunk,
    EditCacheRequest,
    FeedbackRequest,
    IngestResponse,
    MultimodalChatRequest,
    SessionEndRequest,
    TranscriptionResponse,
    VisualIndexResponse,
    VisualSearchResponse,
)
from app.services.audit_service import AuditLogService
from app.services.cache_service import SemanticCacheService
from app.services.document_service import DocumentService
from app.services.ingest_service import IngestService
from app.services.llm_service import LLMService
from app.services.multimodal_service import MultimodalService
from app.services.runtime_services import conversation_store, retrieval_service
from app.services.safety_triage_service import SafetyTriageService
from app.services.service_errors import ServiceConfigurationError
from app.services.stt_service import SpeechToTextService
from app.services.visual_search_service import VisualSearchService


settings = get_settings()
router = APIRouter(prefix=settings.api_prefix)

agent = build_medical_agent()
audit_service = AuditLogService()
cache_service = SemanticCacheService()
document_service = DocumentService(retrieval_service=retrieval_service)
stt_service = SpeechToTextService()
ingest_service = IngestService(retrieval_service=retrieval_service)
visual_search_service = VisualSearchService()
multimodal_service = MultimodalService(agent=agent, visual_search_service=visual_search_service)
safety_triage_service = SafetyTriageService()

ALLOWED_DOCUMENT_EXTENSIONS = {".pdf", ".md", ".txt", ".json", ".xml", ".html", ".htm", ".docx", ".xlsx", ".pptx", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm", ".mp4"}
ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _admin_token_from_header(x_admin_token: str | None, authorization: str | None) -> str | None:
    if x_admin_token:
        return x_admin_token
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return None


def _require_admin(token: str | None) -> None:
    expected = settings.admin_token
    if not expected or not token or not hmac.compare_digest(token, expected):
        raise HTTPException(status_code=401, detail="Unauthorized")


def _source_type_value(value: object) -> str:
    raw = str(value or "unknown")
    return raw if raw in {"guideline", "article", "clinical_note", "patient_education", "radiology_report", "local_policy", "unknown"} else "unknown"


def _metadata_from_json(raw: str | None) -> dict:
    if not raw:
        return {}
    if len(raw) > 32_000:
        raise HTTPException(status_code=413, detail="metadata_json is too large")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="metadata_json must be valid JSON") from exc
    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="metadata_json must be a JSON object")
    return data


def _provider_error_detail(exc: Exception) -> str:
    """Map an upstream model/provider failure to a safe, actionable message.

    The agent calls external providers (OpenAI, Qdrant, rerankers). When one of
    them fails we must return a normal HTTP error so the response still passes
    through CORS and the frontend can show it, instead of an uncaught 500 that
    the browser reports as a generic "Failed to fetch".
    """
    text = str(exc).lower()
    if isinstance(exc, FileNotFoundError) and "medical_lexical_index" in text:
        return (
            "Medical retrieval index storage failed. "
            "Retry once; if it persists, verify the Railway volume mounted at /storage."
        )
    if "insufficient_quota" in text or "exceeded your current quota" in text:
        return (
            "AI provider quota exhausted (HTTP 429 insufficient_quota). "
            "Add billing/credits for the configured OPENAI_API_KEY, or use a funded key."
        )
    if "rate limit" in text or "rate_limit" in text or " 429" in text:
        return "AI provider rate limit reached. Please retry in a moment."
    if "invalid api key" in text or "incorrect api key" in text or "invalid_api_key" in text or " 401" in text:
        return "AI provider rejected the API key. Verify OPENAI_API_KEY in backend/.env."
    detail = str(exc).strip()
    if detail:
        return f"Upstream AI provider request failed ({type(exc).__name__}): {detail[:600]}"
    return f"Upstream AI provider request failed ({type(exc).__name__}). Check backend logs and provider configuration."


def _missing_llm_config() -> list[str]:
    provider = settings.llm_provider.lower().strip()
    missing: list[str]
    if provider == "openai":
        missing = [] if settings.openai_api_key else ["OPENAI_API_KEY"]
    elif provider == "azure_openai":
        missing = []
        if not settings.azure_openai_endpoint:
            missing.append("AZURE_OPENAI_ENDPOINT")
        if not settings.azure_openai_api_key:
            missing.append("AZURE_OPENAI_API_KEY")
        if not settings.azure_openai_chat_deployment:
            missing.append("AZURE_OPENAI_CHAT_DEPLOYMENT")
    elif provider == "anthropic":
        missing = [] if settings.anthropic_api_key else ["ANTHROPIC_API_KEY"]
    elif provider == "gemini":
        missing = [] if settings.gemini_api_key else ["GEMINI_API_KEY"]
    elif provider == "mistral":
        missing = [] if settings.mistral_api_key else ["MISTRAL_API_KEY"]
    else:
        return [f"UNSUPPORTED_LLM_PROVIDER:{settings.llm_provider}"]

    if not missing and not LLMService().is_configured():
        missing.append(f"{provider.upper()}_LLM_CLIENT_UNAVAILABLE")
    return missing


def _missing_stt_config() -> list[str]:
    provider = settings.stt_provider.lower().strip()
    if provider == "openai":
        return [] if settings.openai_api_key else ["OPENAI_API_KEY"]
    if provider == "deepgram":
        return [] if settings.deepgram_api_key else ["DEEPGRAM_API_KEY"]
    if provider == "assemblyai":
        return [] if settings.assemblyai_api_key else ["ASSEMBLYAI_API_KEY"]
    if provider == "azure_speech":
        missing = []
        if not settings.azure_speech_key:
            missing.append("AZURE_SPEECH_KEY")
        if not (settings.azure_speech_region or settings.azure_speech_endpoint):
            missing.append("AZURE_SPEECH_REGION_OR_ENDPOINT")
        return missing
    return [f"UNSUPPORTED_STT_PROVIDER:{settings.stt_provider}"]


def _missing_translation_config() -> list[str]:
    provider = settings.translation_provider.lower().strip()
    if provider == "openai":
        return [] if settings.openai_api_key else ["OPENAI_API_KEY"]
    if provider == "deepl":
        return [] if settings.deepl_api_key else ["DEEPL_API_KEY"]
    if provider == "google_translate":
        return [] if settings.google_translate_api_key else ["GOOGLE_TRANSLATE_API_KEY"]
    if provider == "azure_translator":
        missing = []
        if not settings.azure_translator_key:
            missing.append("AZURE_TRANSLATOR_KEY")
        if not settings.azure_translator_endpoint:
            missing.append("AZURE_TRANSLATOR_ENDPOINT")
        return missing
    return [f"UNSUPPORTED_TRANSLATION_PROVIDER:{settings.translation_provider}"]


def _missing_vision_config() -> list[str]:
    provider = settings.vision_provider.lower().strip()
    if provider == "openai":
        return [] if settings.openai_api_key else ["OPENAI_API_KEY"]
    if provider == "anthropic":
        return [] if settings.anthropic_api_key else ["ANTHROPIC_API_KEY"]
    if provider == "gemini":
        return [] if settings.gemini_api_key else ["GEMINI_API_KEY"]
    if provider == "azure_openai":
        missing = []
        if not settings.azure_openai_endpoint:
            missing.append("AZURE_OPENAI_ENDPOINT")
        if not settings.azure_openai_api_key:
            missing.append("AZURE_OPENAI_API_KEY")
        if not settings.azure_openai_vision_deployment:
            missing.append("AZURE_OPENAI_VISION_DEPLOYMENT")
        return missing
    return [f"UNSUPPORTED_VISION_PROVIDER:{settings.vision_provider}"]


def _missing_embedding_config() -> list[str]:
    provider = settings.embedding_provider.lower().strip()
    if provider == "auto":
        provider = "openai"
    if provider == "openai":
        return [] if settings.openai_api_key else ["OPENAI_API_KEY"]
    if provider == "azure_openai":
        missing = []
        if not settings.azure_openai_endpoint:
            missing.append("AZURE_OPENAI_ENDPOINT")
        if not settings.azure_openai_api_key:
            missing.append("AZURE_OPENAI_API_KEY")
        if not settings.azure_openai_embedding_deployment:
            missing.append("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
        return missing
    if provider == "cohere":
        return [] if settings.cohere_api_key else ["COHERE_API_KEY"]
    if provider == "voyage":
        return [] if settings.voyage_api_key else ["VOYAGE_API_KEY"]
    if provider == "google":
        return [] if settings.gemini_api_key else ["GEMINI_API_KEY"]
    if provider == "mistral":
        return [] if settings.mistral_api_key else ["MISTRAL_API_KEY"]
    return [f"UNSUPPORTED_EMBEDDING_PROVIDER:{settings.embedding_provider}"]


def _missing_retrieval_config() -> list[str]:
    if settings.retrieval_backend in {"sparse_bm25", "bm25", "sparse"}:
        return []
    if settings.retrieval_backend in {"hybrid_faiss", "faiss"} and not settings.require_api_services:
        return []
    missing = list(_missing_embedding_config())
    if not settings.qdrant_url:
        missing.append("QDRANT_URL")
    if not settings.qdrant_api_key:
        missing.append("QDRANT_API_KEY")
    return missing


def _missing_visual_search_config() -> list[str]:
    if not settings.visual_search_enabled:
        return []
    provider = settings.visual_embedding_provider.lower().strip()
    if provider == "voyage":
        missing = []
        if not settings.voyage_api_key:
            missing.append("VOYAGE_API_KEY")
        if not settings.visual_embedding_model:
            missing.append("VISUAL_EMBEDDING_MODEL")
        return missing
    return [f"UNSUPPORTED_VISUAL_EMBEDDING_PROVIDER:{settings.visual_embedding_provider}"]


def _missing_safety_config() -> list[str]:
    return safety_triage_service.missing_config()


def _missing_phi_config() -> list[str]:
    return ingest_service.phi_filter.missing_config()


def _missing_document_ai_config() -> list[str]:
    return ingest_service.document_ai.missing_config()


def _missing_reranker_config() -> list[str]:
    if not settings.neural_reranking_enabled:
        return []
    provider = settings.reranker_provider.lower().strip()
    if provider in {"none", "off", "disabled"}:
        return ["API_RERANKER_PROVIDER_REQUIRED"] if settings.require_api_services else []
    if provider == "auto":
        if settings.cohere_api_key or settings.voyage_api_key or settings.openai_api_key:
            return []
        return ["COHERE_API_KEY_OR_VOYAGE_API_KEY_OR_OPENAI_API_KEY"]
    if provider == "cohere":
        return [] if settings.cohere_api_key else ["COHERE_API_KEY"]
    if provider == "voyage":
        return [] if settings.voyage_api_key else ["VOYAGE_API_KEY"]
    if provider in {"openai", "openai_llm", "llm"}:
        return [] if settings.openai_api_key else ["OPENAI_API_KEY"]
    return [f"UNSUPPORTED_RERANKER_PROVIDER:{settings.reranker_provider}"]


def _missing_product_api_profile_config() -> list[str]:
    if not settings.require_api_services:
        return []

    missing: list[str] = []
    if settings.retrieval_backend != "qdrant_hybrid":
        missing.append("RETRIEVAL_BACKEND=qdrant_hybrid")
    if settings.local_reranker_enabled:
        missing.append("LOCAL_RERANKER_ENABLED=false")
    if settings.use_nli_grounding_verifier:
        missing.append("USE_NLI_GROUNDING_VERIFIER=false")
    if not settings.use_llm_grounding_verifier:
        missing.append("USE_LLM_GROUNDING_VERIFIER=true")
    if settings.llm_provider.lower().strip() in {"local", "none", "disabled"}:
        missing.append("API_LLM_PROVIDER_REQUIRED")
    if settings.stt_provider.lower().strip() in {"local", "none", "disabled"}:
        missing.append("API_STT_PROVIDER_REQUIRED")
    if settings.translation_provider.lower().strip() in {"local", "none", "disabled"}:
        missing.append("API_TRANSLATION_PROVIDER_REQUIRED")
    if settings.vision_provider.lower().strip() in {"local", "none", "disabled"}:
        missing.append("API_VISION_PROVIDER_REQUIRED")
    if settings.embedding_provider.lower().strip() in {"local", "huggingface", "sentence_transformers"}:
        missing.append("API_EMBEDDING_PROVIDER_REQUIRED")
    if settings.neural_reranking_enabled and settings.reranker_provider.lower().strip() in {"local", "local_bge", "bge"}:
        missing.append("API_RERANKER_PROVIDER_REQUIRED")
    return missing


def _missing_chat_config(*, include_vision: bool = False, include_visual_search: bool = False) -> list[str]:
    missing = [
        *_missing_product_api_profile_config(),
        *_missing_safety_config(),
        *_missing_llm_config(),
        *_missing_retrieval_config(),
        *_missing_reranker_config(),
    ]
    if include_vision:
        missing.extend(_missing_vision_config())
    if include_visual_search:
        missing.extend(_missing_visual_search_config())
    return sorted(set(missing))


def _missing_ingest_config() -> list[str]:
    missing = [
        *_missing_retrieval_config(),
        *_missing_phi_config(),
        *_missing_document_ai_config(),
    ]
    return sorted(set(missing))


def _missing_api_service_config() -> list[str]:
    missing = [
        *_missing_product_api_profile_config(),
        *_missing_safety_config(),
        *_missing_phi_config(),
        *_missing_document_ai_config(),
        *_missing_llm_config(),
        *_missing_stt_config(),
        *_missing_translation_config(),
        *_missing_vision_config(),
        *_missing_retrieval_config(),
        *_missing_visual_search_config(),
        *_missing_reranker_config(),
    ]
    return sorted(set(missing))


def _require_runtime_services(service_name: str, missing: list[str]) -> None:
    if not missing:
        return
    joined = ", ".join(sorted(set(missing)))
    raise HTTPException(status_code=503, detail=f"{service_name} is not configured. Missing: {joined}")


async def _read_upload(
    file: UploadFile,
    *,
    max_mb: int,
    allowed_extensions: set[str] | None = None,
    required_mime_prefix: str | None = None,
) -> bytes:
    filename = file.filename or ""
    extension = Path(filename).suffix.lower()
    if allowed_extensions is not None and extension not in allowed_extensions:
        allowed = ", ".join(sorted(allowed_extensions))
        raise HTTPException(status_code=415, detail=f"Unsupported file type. Allowed extensions: {allowed}")
    if required_mime_prefix and not (file.content_type or "").startswith(required_mime_prefix):
        raise HTTPException(status_code=415, detail=f"Unsupported media type. Expected {required_mime_prefix}*")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    max_bytes = max_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(status_code=413, detail=f"Uploaded file is larger than {max_mb} MB")
    return content


@router.get("/status")
async def agent_status() -> dict[str, object]:
    missing = _missing_api_service_config()
    return {
        "status": "ready" if not missing else "configuration_required",
        "agent": "Medical Agentic RAG v1",
        "product_profile": "api_key_only" if settings.require_api_services else "local_development_allowed",
        "requires_api_services": settings.require_api_services,
        "openai_configured": bool(settings.openai_api_key),
        "qdrant_configured": bool(settings.qdrant_url),
        "missing": missing,
        "stt_model": settings.stt_model,
        "translation_model": settings.translation_model,
        "vision_model": settings.vision_model,
        "chat_model": settings.chat_model,
        "safety": safety_triage_service.diagnostics(),
        "phi_redaction": ingest_service.phi_filter.diagnostics(),
        "document_ai": ingest_service.document_ai.diagnostics(),
        "embedding_provider": settings.embedding_provider,
        "openai_embedding_model": settings.openai_embedding_model,
        "neural_reranking_enabled": settings.neural_reranking_enabled,
        "reranker_provider": retrieval_service.reranker_service.diagnostics(),
        "visual_search": visual_search_service.diagnostics(),
    }


@router.get("/health")
async def api_health() -> dict[str, object]:
    stats = retrieval_service.index_stats()
    return {
        "status": "ok",
        "app": settings.app_name,
        "api_prefix": settings.api_prefix,
        "documents": stats.get("document_count", 0),
        "retrieval_backend": stats.get("retrieval_backend"),
    }


@router.get("/health/ready")
async def api_ready(response: Response) -> dict[str, object]:
    stats = retrieval_service.index_stats()
    missing = _missing_api_service_config()

    ready = not missing and stats.get("document_count", 0) > 0
    if not ready:
        response.status_code = 503
    return {
        "status": "ready" if ready else "not_ready",
        "missing": missing,
        "stats": stats,
    }


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents() -> DocumentListResponse:
    return DocumentListResponse(documents=document_service.list_sources())


@router.get("/documents/index")
async def index_status() -> dict:
    stats = retrieval_service.index_stats()
    missing = _missing_api_service_config()
    services_ready = not missing
    return {
        "status": "ready" if stats.get("qdrant_status") == "ready" and services_ready else "configuration_required",
        "product_profile": "api_key_only" if settings.require_api_services else "local_development_allowed",
        "requires_api_services": settings.require_api_services,
        "openai_configured": bool(settings.openai_api_key),
        "qdrant_configured": bool(settings.qdrant_url),
        "missing": missing,
        "llm_tool_calling_enabled": settings.use_llm_tool_calling and bool(settings.openai_api_key),
        "safety": safety_triage_service.diagnostics(),
        "phi_redaction": ingest_service.phi_filter.diagnostics(),
        "document_ai": ingest_service.document_ai.diagnostics(),
        "reranker": retrieval_service.reranker_service.diagnostics(),
        "visual_search": visual_search_service.diagnostics(),
        "stats": stats,
    }


@router.post("/safety/triage")
async def safety_triage(request: ChatRequest) -> dict:
    _require_runtime_services("Safety triage", _missing_safety_config())
    try:
        return (await safety_triage_service.assess(request.message)).model_dump(mode="json")
    except ServiceConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/documents/rebuild_index")
async def rebuild_index(
    admin_token: str | None = Form(None),
    x_admin_token: str | None = Header(None, alias="X-Admin-Token"),
    authorization: str | None = Header(None),
) -> dict:
    _require_admin(admin_token or _admin_token_from_header(x_admin_token, authorization))
    _require_runtime_services("Retrieval indexing", _missing_retrieval_config())
    return {"status": "rebuilt", "stats": retrieval_service.rebuild_index()}


@router.get("/documents/{document_id}", response_model=DocumentDetailResponse)
async def get_document(document_id: str) -> DocumentDetailResponse:
    document = retrieval_service.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    return DocumentDetailResponse(
        id=str(document["id"]),
        source=str(document.get("source") or "unknown"),
        source_type=_source_type_value(document.get("source_type")),
        parent_count=int(document.get("parent_count") or 0),
        child_count=int(document.get("child_count") or 0),
        metadata=dict(document.get("metadata") or {}),
    )


@router.get("/documents/{document_id}/chunks", response_model=DocumentChunksResponse)
async def get_document_chunks(
    document_id: str,
    include_content: bool = Query(False),
) -> DocumentChunksResponse:
    if not retrieval_service.get_document(document_id):
        raise HTTPException(status_code=404, detail="Document not found")
    chunks = [
        DocumentChunk(
            id=str(chunk["id"]),
            parent_id=str(chunk["parent_id"]),
            document_id=str(chunk["document_id"]),
            source=str(chunk.get("source") or "unknown"),
            source_type=_source_type_value(chunk.get("source_type")),
            section=chunk.get("section"),
            page=chunk.get("page"),
            section_type=chunk.get("section_type"),
            clinical_tags=list(chunk.get("clinical_tags") or []),
            has_table=bool(chunk.get("has_table")),
            has_dosage=bool(chunk.get("has_dosage")),
            chunk_role=chunk.get("chunk_role"),
            snippet=chunk.get("snippet"),
            content=chunk.get("content"),
        )
        for chunk in retrieval_service.list_document_chunks(document_id, include_content=include_content)
    ]
    return DocumentChunksResponse(document_id=document_id, chunks=chunks)


@router.delete("/documents/{document_id}", response_model=DeleteDocumentResponse)
async def delete_document(
    document_id: str,
    admin_token: str | None = Query(None),
    x_admin_token: str | None = Header(None, alias="X-Admin-Token"),
    authorization: str | None = Header(None),
) -> DeleteDocumentResponse:
    _require_admin(admin_token or _admin_token_from_header(x_admin_token, authorization))
    deleted = retrieval_service.delete_document(document_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
    audit_service.write_event("document_delete", {"document_id": document_id})
    return DeleteDocumentResponse(status="deleted", document_id=document_id, deleted=True)


@router.get("/pdfs")
async def jrwest_compatible_document_list() -> dict[str, list[str]]:
    docs = document_service.list_sources()
    return {"pdfs": ["All", *[doc.name for doc in docs]]}


@router.post("/stt/transcribe", response_model=TranscriptionResponse)
async def transcribe_audio(
    file: UploadFile = File(...),
    target_language: str = Form("en"),
) -> TranscriptionResponse:
    translation_missing = _missing_translation_config() if target_language.lower() in {"en", "en-us", "en-gb"} else []
    _require_runtime_services("Speech transcription", sorted(set(_missing_stt_config() + translation_missing)))
    audio_bytes = await _read_upload(
        file,
        max_mb=settings.max_audio_upload_mb,
        allowed_extensions=ALLOWED_AUDIO_EXTENSIONS,
    )
    try:
        response = await stt_service.transcribe(
            audio_bytes,
            filename=file.filename or "audio",
            target_language=target_language,
        )
    except ServiceConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    audit_service.write_event(
        "stt_transcribe",
        {
            "filename": file.filename,
            "target_language": target_language,
            "entity_count": len(response.clinical_entities),
            "warnings": response.warnings,
        },
    )
    return response


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    _require_runtime_services("Chat", _missing_chat_config())
    safety_preview = assess_medical_safety(request.message)
    allow_cache = safety_preview.category.value == "normal" and not request.conversation_id

    cached = cache_service.find(request.message, request.source_filter) if allow_cache else None
    if cached:
        audit_service.write_event(
            "chat_cache_hit",
            {"query": request.message, "source_filter": request.source_filter, "cache_id": cached.id},
        )
        return cached.response

    try:
        result = await agent.ainvoke(
            {
                "query": request.message,
                "conversation_id": request.conversation_id,
                "source_filter": request.source_filter,
                "user_role": request.user_role,
                "locale": request.locale,
                "conversation_summary": conversation_store.get_summary(request.conversation_id),
                "chat_history": conversation_store.get_last_turn(request.conversation_id),
            }
        )
    except ServiceConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # upstream model/provider failure -> readable error
        audit_service.write_event(
            "chat_error",
            {"query": request.message, "error_type": type(exc).__name__},
        )
        raise HTTPException(status_code=502, detail=_provider_error_detail(exc)) from exc
    response = ChatResponse(**result)
    conversation_store.save(
        request.conversation_id,
        result.get("conversation_summary", ""),
        request.message,
        response.answer,
    )
    cache_id = (
        cache_service.add(request.message, request.source_filter, response)
        if allow_cache and response.safety_category.value == "normal"
        else None
    )
    response.id = cache_id
    audit_service.write_event(
        "chat_answer",
        {
            "query": request.message,
            "source_filter": request.source_filter,
            "cache_id": cache_id,
            "safety_category": response.safety_category.value,
            "evidence_status": response.evidence_status.value,
            "citation_count": len(response.citations),
            "trace": response.trace,
        },
    )
    return response


@router.get("/ask")
async def jrwest_compatible_ask(
    question: str,
    pdf_filter: str = "All",
) -> dict:
    source_filter = None if pdf_filter == "All" else pdf_filter
    response = await chat(ChatRequest(message=question, source_filter=source_filter))
    return {
        "id": response.id,
        "type": "answer",
        "answer": response.answer,
        "info": {
            "citations": [citation.model_dump(mode="json") for citation in response.citations],
            "safety": response.safety.model_dump(mode="json") if response.safety else None,
            "grounding": response.grounding.model_dump(mode="json") if response.grounding else None,
            "process": response.trace,
        },
    }


@router.post("/chat/multimodal", response_model=ChatResponse)
async def multimodal_chat(request: MultimodalChatRequest) -> ChatResponse:
    _require_runtime_services(
        "Multimodal chat",
        _missing_chat_config(
            include_vision=bool(request.image_base64),
            include_visual_search=bool(request.image_base64 and settings.visual_search_enabled),
        ),
    )
    try:
        response = await multimodal_service.answer(request)
    except ServiceConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:  # upstream model/provider failure -> readable error
        audit_service.write_event(
            "multimodal_chat_error",
            {"message": request.message, "error_type": type(exc).__name__},
        )
        raise HTTPException(status_code=502, detail=_provider_error_detail(exc)) from exc
    audit_service.write_event(
        "multimodal_chat",
        {
            "message": request.message,
            "has_image": bool(request.image_base64),
            "image_mime_type": request.image_mime_type,
            "safety_category": response.safety_category.value,
        },
    )
    return response


@router.post("/chat/multimodal/upload", response_model=ChatResponse)
async def multimodal_chat_upload(
    message: str = Form(...),
    file: UploadFile = File(...),
    conversation_id: str | None = Form(None),
    source_filter: str | None = Form(None),
    user_role: str | None = Form(None),
    locale: str = Form("vi-VN"),
) -> ChatResponse:
    content = await _read_upload(
        file,
        max_mb=settings.max_image_upload_mb,
        required_mime_prefix="image/",
    )
    image_mime_type = file.content_type or "image/png"

    request = MultimodalChatRequest(
        message=message,
        image_base64=base64.b64encode(content).decode("ascii"),
        image_mime_type=image_mime_type,
        conversation_id=conversation_id,
        source_filter=source_filter,
        user_role=user_role,
        locale=locale,
    )
    return await multimodal_chat(request)


@router.get("/visual/index")
async def visual_index_status(
    admin_token: str | None = Query(None),
    x_admin_token: str | None = Header(None, alias="X-Admin-Token"),
    authorization: str | None = Header(None),
) -> dict:
    _require_admin(admin_token or _admin_token_from_header(x_admin_token, authorization))
    diagnostics = visual_search_service.diagnostics()
    return {
        "status": "ready" if diagnostics["available"] else "unavailable",
        "diagnostics": diagnostics,
        "assets": visual_search_service.list_assets(),
    }


@router.post("/visual/index", response_model=VisualIndexResponse)
async def index_visual_asset(
    file: UploadFile = File(...),
    source: str | None = Form(None),
    metadata_json: str | None = Form(None),
    admin_token: str | None = Form(None),
    x_admin_token: str | None = Header(None, alias="X-Admin-Token"),
    authorization: str | None = Header(None),
) -> VisualIndexResponse:
    _require_admin(admin_token or _admin_token_from_header(x_admin_token, authorization))
    _require_runtime_services("Visual search", _missing_visual_search_config())
    content = await _read_upload(
        file,
        max_mb=settings.max_image_upload_mb,
        allowed_extensions=ALLOWED_IMAGE_EXTENSIONS,
        required_mime_prefix="image/",
    )
    try:
        result = visual_search_service.index_image(
            content,
            filename=file.filename or "visual-asset",
            source=source,
            mime_type=file.content_type,
            metadata=_metadata_from_json(metadata_json),
        )
    except ServiceConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Visual indexing failed: {type(exc).__name__}") from exc

    audit_service.write_event(
        "visual_index",
        {
            "filename": file.filename,
            "asset_id": result.get("asset_id"),
            "source": result.get("source"),
            "vector_count": result.get("vector_count"),
        },
    )
    return VisualIndexResponse(**result)


@router.post("/visual/search/upload", response_model=VisualSearchResponse)
async def visual_search_upload(
    file: UploadFile = File(...),
    text: str | None = Form(None),
    limit: int | None = Form(None),
    admin_token: str | None = Form(None),
    x_admin_token: str | None = Header(None, alias="X-Admin-Token"),
    authorization: str | None = Header(None),
) -> VisualSearchResponse:
    _require_admin(admin_token or _admin_token_from_header(x_admin_token, authorization))
    _require_runtime_services("Visual search", _missing_visual_search_config())
    content = await _read_upload(
        file,
        max_mb=settings.max_image_upload_mb,
        allowed_extensions=ALLOWED_IMAGE_EXTENSIONS,
        required_mime_prefix="image/",
    )
    try:
        results = visual_search_service.search(
            image_bytes=content,
            text=text,
            limit=limit or settings.visual_top_k,
        )
    except ServiceConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Visual search failed: {type(exc).__name__}") from exc
    return VisualSearchResponse(
        status="ready" if visual_search_service.available() else "unavailable",
        results=results,
        diagnostics=visual_search_service.diagnostics(),
    )


@router.post("/documents/ingest", response_model=IngestResponse)
async def ingest_document(
    file: UploadFile = File(...),
    admin_token: str | None = Form(None),
    source_name: str | None = Form(None),
    metadata_json: str | None = Form(None),
    x_admin_token: str | None = Header(None, alias="X-Admin-Token"),
    authorization: str | None = Header(None),
) -> IngestResponse:
    _require_admin(admin_token or _admin_token_from_header(x_admin_token, authorization))
    _require_runtime_services("Document ingest", _missing_ingest_config())
    content = await _read_upload(
        file,
        max_mb=settings.max_document_upload_mb,
        allowed_extensions=ALLOWED_DOCUMENT_EXTENSIONS,
    )
    try:
        response = await ingest_service.ingest(
            content,
            filename=file.filename or "document",
            source_name=source_name,
            metadata=_metadata_from_json(metadata_json),
        )
    except ServiceConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    audit_service.write_event(
        "document_ingest",
        {
            "filename": file.filename,
            "document_id": response.document_id,
            "source_type": response.source_type.value,
            "chunks_indexed": response.chunks_indexed,
        },
    )
    return response


@router.post("/session/documents/ingest", response_model=IngestResponse)
async def ingest_session_document(
    file: UploadFile = File(...),
    conversation_id: str = Form(...),
) -> IngestResponse:
    _require_runtime_services("Document ingest", _missing_ingest_config())
    content = await _read_upload(
        file,
        max_mb=settings.max_document_upload_mb,
        allowed_extensions=ALLOWED_DOCUMENT_EXTENSIONS,
    )
    filename = file.filename or "session-document"
    session_key = hashlib.sha256(conversation_id.encode("utf-8")).hexdigest()[:12]
    digest = hashlib.sha256(content + filename.encode("utf-8")).hexdigest()[:16]
    source_name = f"Session: {filename}"
    try:
        response = await ingest_service.ingest(
            content,
            filename=filename,
            document_id=f"session-{session_key}-{digest}",
            source_name=source_name,
            metadata={
                "session_id": conversation_id,
                "temporary_session_document": True,
                "section_prefix": source_name,
                "original_filename": filename,
            },
        )
    except ServiceConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    audit_service.write_event(
        "session_document_ingest",
        {
            "filename": filename,
            "document_id": response.document_id,
            "conversation_id": conversation_id,
            "source_type": response.source_type.value,
            "chunks_indexed": response.chunks_indexed,
            "status": response.status,
        },
    )
    return response


@router.post("/session/end")
async def end_session(request: SessionEndRequest) -> dict[str, object]:
    deleted_documents = retrieval_service.delete_session_documents(request.conversation_id)
    conversation_store.reset(request.conversation_id)
    audit_service.write_event(
        "session_end",
        {
            "conversation_id": request.conversation_id,
            "deleted_documents": deleted_documents,
        },
    )
    return {
        "status": "ended",
        "conversation_id": request.conversation_id,
        "deleted_documents": deleted_documents,
    }


@router.post("/upload_pdf", response_model=IngestResponse)
async def jrwest_compatible_upload(
    file: UploadFile = File(...),
    admin_token: str | None = Form(None),
    x_admin_token: str | None = Header(None, alias="X-Admin-Token"),
    authorization: str | None = Header(None),
) -> IngestResponse:
    _require_admin(admin_token or _admin_token_from_header(x_admin_token, authorization))
    _require_runtime_services("Document ingest", _missing_ingest_config())
    content = await _read_upload(
        file,
        max_mb=settings.max_document_upload_mb,
        allowed_extensions=ALLOWED_DOCUMENT_EXTENSIONS,
    )
    try:
        response = await ingest_service.ingest(content, filename=file.filename or "document")
    except ServiceConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    audit_service.write_event(
        "document_ingest",
        {
            "filename": file.filename,
            "document_id": response.document_id,
            "source_type": response.source_type.value,
            "chunks_indexed": response.chunks_indexed,
        },
    )
    return response


@router.get("/cache", response_model=CacheListResponse)
async def get_cache(
    admin_token: str | None = Query(None),
    x_admin_token: str | None = Header(None, alias="X-Admin-Token"),
    authorization: str | None = Header(None),
) -> CacheListResponse:
    _require_admin(admin_token or _admin_token_from_header(x_admin_token, authorization))
    return CacheListResponse(cache=cache_service.list_records())


@router.post("/cache/feedback")
async def cache_feedback(request: FeedbackRequest) -> dict[str, str]:
    if not cache_service.add_feedback(request.cache_id, request.is_like):
        raise HTTPException(status_code=404, detail="Cache ID not found")
    audit_service.write_event(
        "cache_feedback",
        {"cache_id": request.cache_id, "is_like": request.is_like},
    )
    return {"status": "ok"}


@router.post("/cache/edit")
async def edit_cache(
    request: EditCacheRequest,
    x_admin_token: str | None = Header(None, alias="X-Admin-Token"),
    authorization: str | None = Header(None),
) -> dict[str, str]:
    _require_admin(request.admin_token or _admin_token_from_header(x_admin_token, authorization))
    if not cache_service.edit_response(request.cache_id, request.new_answer):
        raise HTTPException(status_code=404, detail="Cache ID not found")
    audit_service.write_event("cache_edit", {"cache_id": request.cache_id})
    return {"status": "ok", "message": "Cache updated"}
