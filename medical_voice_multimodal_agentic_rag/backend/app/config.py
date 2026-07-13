from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Medical Voice Multimodal Agentic RAG"
    api_prefix: str = "/api/v1"
    cors_origins: str = "http://localhost:5174,http://127.0.0.1:5174,http://localhost:4174,http://127.0.0.1:4174"
    chat_model: str = "gpt-5.5"
    llm_provider: str = "openai"
    vision_model: str = "gpt-5.5"
    vision_provider: str = "openai"
    stt_model: str = "gpt-4o-transcribe"
    stt_provider: str = "openai"
    translation_model: str = "gpt-5.5"
    translation_provider: str = "openai"
    default_stt_language: str = "vi"
    openai_api_key: str = ""
    openai_base_url: str = ""
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_api_version: str = "2025-01-01-preview"
    azure_openai_chat_deployment: str = ""
    azure_openai_vision_deployment: str = ""
    azure_openai_embedding_deployment: str = ""
    deepgram_api_key: str = ""
    deepgram_model: str = "nova-3"
    assemblyai_api_key: str = ""
    assemblyai_speech_model: str = "universal"
    azure_speech_key: str = ""
    azure_speech_region: str = ""
    azure_speech_endpoint: str = ""
    deepl_api_key: str = ""
    deepl_api_url: str = "https://api-free.deepl.com/v2/translate"
    google_translate_api_key: str = ""
    azure_translator_key: str = ""
    azure_translator_region: str = ""
    azure_translator_endpoint: str = "https://api.cognitive.microsofttranslator.com"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-opus-4-8"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-pro"
    mistral_api_key: str = ""
    mistral_model: str = "mistral-large-latest"
    cohere_api_key: str = ""
    cohere_embedding_model: str = "embed-multilingual-v3.0"
    voyage_api_key: str = ""
    voyage_embedding_model: str = "voyage-3-large"
    google_embedding_model: str = "models/text-embedding-004"
    mistral_embedding_model: str = "mistral-embed"
    safety_provider: str = "openai_moderation"
    safety_moderation_model: str = "omni-moderation-latest"
    phi_provider: str = "aws_comprehend_medical"
    phi_confidence_threshold: float = 0.75
    document_ai_provider: str = "aws_textract"
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    aws_session_token: str = ""
    aws_region: str = "us-east-1"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    retrieval_backend: str = "qdrant_hybrid"
    require_api_services: bool = True
    embedding_provider: str = "openai"
    openai_embedding_model: str = "text-embedding-3-large"
    dense_weight: float = 0.65
    sparse_weight: float = 0.35
    retrieval_score_threshold: float = 0.15
    use_mmr_reranking: bool = True
    rerank_candidate_multiplier: int = 4
    mmr_lambda: float = 0.72
    neural_reranking_enabled: bool = True
    reranker_provider: str = "auto"
    reranker_model: str = "rerank-v4.0-pro"
    voyage_rerank_model: str = "rerank-2.5"
    openai_rerank_model: str = "gpt-5.5"
    local_reranker_enabled: bool = False
    local_reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_max_candidates: int = 40
    reranker_max_document_chars: int = 3500
    reranker_timeout_seconds: int = 20
    reranker_weight: float = 0.72
    visual_search_enabled: bool = True
    visual_index_path: str = "./storage/visual_index"
    visual_embedding_provider: str = "voyage"
    visual_embedding_model: str = "voyage-multimodal-3.5"
    visual_embedding_timeout_seconds: int = 45
    visual_late_interaction_grid: int = 3
    visual_top_k: int = 4
    visual_min_score: float = 0.18
    vector_store_path: str = "./storage/faiss"
    qdrant_db_path: str = "./storage/qdrant"
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_collection: str = "medical_child_chunks"
    sparse_vector_name: str = "sparse"
    document_store_path: str = "./storage/documents"
    cache_store_path: str = "./storage/cache/semantic_cache.json"
    audit_log_path: str = "./storage/audit/audit.jsonl"
    admin_token: str = "admin123"
    max_document_upload_mb: int = 25
    max_audio_upload_mb: int = 50
    max_image_upload_mb: int = 10
    max_tool_calls: int = 8
    max_iterations: int = 10
    use_llm_tool_calling: bool = True
    use_llm_grounding_verifier: bool = True
    use_nli_grounding_verifier: bool = False
    nli_model: str = "MoritzLaurer/deberta-v3-base-zeroshot-v1.1-all-33"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


@lru_cache
def get_settings() -> Settings:
    return Settings()
