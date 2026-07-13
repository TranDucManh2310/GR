from pathlib import Path
import asyncio
import sys
import unittest


BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.qdrant_hybrid_service import QdrantHybridService
from app.services.grounding_service import GroundingService
from app.services.reranker_service import NeuralRerankerService
from app.services.service_errors import ServiceConfigurationError
from app.services.stt_service import SpeechToTextService
from app.services.translation_service import MedicalTranslationService
from app.config import get_settings


class _StrictQdrantService(QdrantHybridService):
    def available(self) -> bool:
        return True


class _FailingProviderClients:
    async def transcribe_audio(self, **kwargs):
        raise ServiceConfigurationError("OPENAI_API_KEY is required for the selected provider.")

    async def translate_to_english(self, **kwargs):
        raise ServiceConfigurationError("OPENAI_API_KEY is required for the selected provider.")


class _FailingReranker(NeuralRerankerService):
    def _rerank_with_openai(self, query, documents):
        raise RuntimeError("provider unavailable")


class _FailingLLM:
    def invoke(self, prompt):
        raise RuntimeError("provider unavailable")


class _ConfiguredFailingLLMService:
    def get_chat_model(self, temperature=0.0):
        return _FailingLLM()


class ProviderStrictModeTest(unittest.TestCase):
    def setUp(self):
        settings = get_settings()
        self._original = {
            "require_api_services": settings.require_api_services,
            "qdrant_url": settings.qdrant_url,
            "qdrant_api_key": settings.qdrant_api_key,
            "embedding_provider": settings.embedding_provider,
            "openai_api_key": settings.openai_api_key,
            "neural_reranking_enabled": settings.neural_reranking_enabled,
            "reranker_provider": settings.reranker_provider,
            "use_llm_grounding_verifier": settings.use_llm_grounding_verifier,
        }

    def tearDown(self):
        settings = get_settings()
        for key, value in self._original.items():
            setattr(settings, key, value)

    def test_qdrant_search_requires_managed_api_config(self):
        service = _StrictQdrantService()
        service.settings.qdrant_url = ""
        service.settings.qdrant_api_key = ""
        service.settings.embedding_provider = "openai"
        service.settings.openai_api_key = ""

        with self.assertRaises(ServiceConfigurationError):
            service.search("aspirin", limit=3)

    def test_stt_service_does_not_return_placeholder_transcript(self):
        service = SpeechToTextService()
        service.provider_clients = _FailingProviderClients()

        with self.assertRaises(ServiceConfigurationError):
            asyncio.run(service.transcribe(b"audio", filename="sample.wav"))

    def test_translation_service_does_not_fallback_to_source_text(self):
        service = MedicalTranslationService()
        service.provider_clients = _FailingProviderClients()

        with self.assertRaises(ServiceConfigurationError):
            asyncio.run(service.translate_to_english("xin chao", source_language="vi"))

    def test_reranker_does_not_fallback_when_api_provider_fails(self):
        settings = get_settings()
        settings.require_api_services = True
        settings.neural_reranking_enabled = True
        settings.reranker_provider = "openai"
        settings.openai_api_key = "test-key"
        service = _FailingReranker()

        with self.assertRaises(ServiceConfigurationError):
            service.rerank(
                "aspirin",
                [{"snippet": "aspirin evidence", "score": 1.0}, {"snippet": "other", "score": 0.5}],
                limit=2,
            )

    def test_grounding_verifier_does_not_fallback_when_llm_api_fails(self):
        settings = get_settings()
        settings.require_api_services = True
        settings.use_llm_grounding_verifier = True
        service = GroundingService()
        service.llm_service = _ConfiguredFailingLLMService()

        with self.assertRaises(ServiceConfigurationError):
            service.check(
                answer="Aspirin can increase bleeding risk.",
                contexts=[{"source": "Drug guide", "content": "Aspirin may increase bleeding risk."}],
            )


if __name__ == "__main__":
    unittest.main()
