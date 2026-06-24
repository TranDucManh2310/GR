from app.services.medical_text_normalizer import MedicalTextNormalizer
from app.services.provider_clients import ProviderClients
from app.config import get_settings
from app.services.service_errors import ServiceConfigurationError


class MedicalTranslationService:
    """Translate medical transcripts into English using the selected API provider."""

    def __init__(self):
        self.normalizer = MedicalTextNormalizer()
        self.provider_clients = ProviderClients()
        self.settings = get_settings()

    async def translate_to_english(self, text: str, source_language: str | None = None) -> tuple[str, list[str]]:
        if not text.strip():
            return "", []
        try:
            return await self.provider_clients.translate_to_english(
                text=text,
                source_language=source_language,
            )
        except ServiceConfigurationError:
            if self.settings.require_api_services:
                raise
            return text, ["Translation provider is not configured; returned normalized source text for local development."]

    def normalize_english(self, text: str) -> str:
        return self.normalizer.normalize(text)
