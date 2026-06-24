from app.services.medical_text_normalizer import MedicalTextNormalizer
from app.services.provider_clients import ProviderClients


class MedicalTranslationService:
    """Translate medical transcripts into English using the selected API provider."""

    def __init__(self):
        self.normalizer = MedicalTextNormalizer()
        self.provider_clients = ProviderClients()

    async def translate_to_english(self, text: str, source_language: str | None = None) -> tuple[str, list[str]]:
        if not text.strip():
            return "", []
        return await self.provider_clients.translate_to_english(
            text=text,
            source_language=source_language,
        )

    def normalize_english(self, text: str) -> str:
        return self.normalizer.normalize(text)
