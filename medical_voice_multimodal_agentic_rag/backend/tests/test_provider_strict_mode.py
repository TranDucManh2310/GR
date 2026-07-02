from pathlib import Path
import asyncio
import sys
import unittest


BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.qdrant_hybrid_service import QdrantHybridService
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


class ProviderStrictModeTest(unittest.TestCase):
    def setUp(self):
        settings = get_settings()
        self._original = {
            "qdrant_url": settings.qdrant_url,
            "qdrant_api_key": settings.qdrant_api_key,
            "embedding_provider": settings.embedding_provider,
            "openai_api_key": settings.openai_api_key,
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


if __name__ == "__main__":
    unittest.main()
