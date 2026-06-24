import hashlib

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile

from app.agents.guardrails import assess_medical_safety
from app.agents.graph import build_medical_agent
from app.config import get_settings
from app.schemas import (
    CacheListResponse,
    ChatRequest,
    ChatResponse,
    DocumentListResponse,
    EditCacheRequest,
    FeedbackRequest,
    IngestResponse,
    MultimodalChatRequest,
    SessionEndRequest,
    TranscriptionResponse,
)
from app.services.audit_service import AuditLogService
from app.services.cache_service import SemanticCacheService
from app.services.document_service import DocumentService
from app.services.ingest_service import IngestService
from app.services.multimodal_service import MultimodalService
from app.services.runtime_services import conversation_store, retrieval_service
from app.services.service_errors import ServiceConfigurationError
from app.services.stt_service import SpeechToTextService


settings = get_settings()
router = APIRouter(prefix=settings.api_prefix)

agent = build_medical_agent()
audit_service = AuditLogService()
cache_service = SemanticCacheService()
document_service = DocumentService(retrieval_service=retrieval_service)
stt_service = SpeechToTextService()
ingest_service = IngestService(retrieval_service=retrieval_service)
multimodal_service = MultimodalService(agent=agent)


@router.get("/status")
async def agent_status() -> dict[str, object]:
    return {
        "status": "ready",
        "agent": "Medical Agentic RAG v1",
        "requires_api_services": settings.require_api_services,
        "openai_configured": bool(settings.openai_api_key),
        "qdrant_configured": bool(settings.qdrant_url),
        "stt_model": settings.stt_model,
        "translation_model": settings.translation_model,
        "vision_model": settings.vision_model,
        "chat_model": settings.chat_model,
        "embedding_provider": settings.embedding_provider,
        "openai_embedding_model": settings.openai_embedding_model,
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


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents() -> DocumentListResponse:
    return DocumentListResponse(documents=document_service.list_sources())


@router.get("/documents/index")
async def index_status() -> dict:
    stats = retrieval_service.index_stats()
    services_ready = bool(settings.openai_api_key and settings.qdrant_url)
    return {
        "status": "ready" if stats.get("qdrant_status") == "ready" and services_ready else "configuration_required",
        "requires_api_services": settings.require_api_services,
        "openai_configured": bool(settings.openai_api_key),
        "qdrant_configured": bool(settings.qdrant_url),
        "llm_tool_calling_enabled": settings.use_llm_tool_calling and bool(settings.openai_api_key),
        "stats": stats,
    }


@router.post("/documents/rebuild_index")
async def rebuild_index(admin_token: str = Form(None)) -> dict:
    if admin_token != settings.admin_token:
        raise HTTPException(status_code=401, detail="Unauthorized")
    return {"status": "rebuilt", "stats": retrieval_service.rebuild_index()}


@router.get("/pdfs")
async def jrwest_compatible_document_list() -> dict[str, list[str]]:
    docs = document_service.list_sources()
    return {"pdfs": ["All", *[doc.name for doc in docs]]}


@router.post("/stt/transcribe", response_model=TranscriptionResponse)
async def transcribe_audio(
    file: UploadFile = File(...),
    target_language: str = Form("en"),
) -> TranscriptionResponse:
    audio_bytes = await file.read()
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
    safety_preview = assess_medical_safety(request.message)
    allow_cache = safety_preview.category.value == "normal" and not request.conversation_id

    cached = cache_service.find(request.message, request.source_filter) if allow_cache else None
    if cached:
        audit_service.write_event(
            "chat_cache_hit",
            {"query": request.message, "source_filter": request.source_filter, "cache_id": cached.id},
        )
        return cached.response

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
    response = ChatResponse(**result)
    conversation_store.save(
        request.conversation_id,
        result.get("conversation_summary", ""),
        request.message,
        response.answer,
    )
    cache_id = cache_service.add(request.message, request.source_filter, response) if allow_cache else None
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
    try:
        response = await multimodal_service.answer(request)
    except ServiceConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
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


@router.post("/documents/ingest", response_model=IngestResponse)
async def ingest_document(file: UploadFile = File(...)) -> IngestResponse:
    content = await file.read()
    response = await ingest_service.ingest(content, filename=file.filename or "document")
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
    content = await file.read()
    filename = file.filename or "session-document"
    session_key = hashlib.sha256(conversation_id.encode("utf-8")).hexdigest()[:12]
    digest = hashlib.sha256(content + filename.encode("utf-8")).hexdigest()[:16]
    source_name = f"Session: {filename}"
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
    admin_token: str = Form(None),
) -> IngestResponse:
    if admin_token != settings.admin_token:
        raise HTTPException(status_code=401, detail="Unauthorized")
    return await ingest_document(file)


@router.get("/cache", response_model=CacheListResponse)
async def get_cache(admin_token: str = Query(None)) -> CacheListResponse:
    if admin_token != settings.admin_token:
        raise HTTPException(status_code=401, detail="Unauthorized")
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
async def edit_cache(request: EditCacheRequest) -> dict[str, str]:
    if request.admin_token != settings.admin_token:
        raise HTTPException(status_code=401, detail="Unauthorized")
    if not cache_service.edit_response(request.cache_id, request.new_answer):
        raise HTTPException(status_code=404, detail="Cache ID not found")
    audit_service.write_event("cache_edit", {"cache_id": request.cache_id})
    return {"status": "ok", "message": "Cache updated"}
