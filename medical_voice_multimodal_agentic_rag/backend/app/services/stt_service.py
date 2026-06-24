from app.config import get_settings
from app.schemas import TranscriptionResponse
from app.services.medical_text_normalizer import MedicalTextNormalizer
from app.services.provider_clients import ProviderClients
from app.services.service_errors import ServiceConfigurationError
from app.services.translation_service import MedicalTranslationService


class SpeechToTextService:
    def __init__(self):
        self.settings = get_settings()
        self.normalizer = MedicalTextNormalizer()
        self.provider_clients = ProviderClients()
        self.translation_service = MedicalTranslationService()

    async def transcribe(
        self,
        audio_bytes: bytes,
        filename: str,
        target_language: str = "en",
    ) -> TranscriptionResponse:
        if not audio_bytes:
            return TranscriptionResponse(
                text="",
                normalized_text="",
                english_text="",
                normalized_english_text="",
                confidence=0.0,
                source_language="unknown",
                target_language=target_language,
                warnings=["Không có dữ liệu âm thanh."],
            )

        try:
            text, source_language, stt_warnings = await self.provider_clients.transcribe_audio(
                audio_bytes=audio_bytes,
                filename=filename,
            )
        except ServiceConfigurationError:
            if self.settings.require_api_services:
                raise
            text = (
                f"Local development transcript placeholder for {filename}. "
                "Configure OPENAI_API_KEY, Deepgram, AssemblyAI, or Azure Speech for real transcription."
            )
            source_language = self.settings.default_stt_language
            stt_warnings = ["STT provider is not configured; returned a local development placeholder transcript."]
        source_language = source_language or self.settings.default_stt_language
        normalized_text = self.normalizer.normalize(text)
        english_text = None
        normalized_english_text = None
        translation_warnings: list[str] = []

        if target_language.lower() in {"en", "en-us", "en-gb"}:
            english_text, translation_warnings = await self.translation_service.translate_to_english(
                normalized_text,
                source_language=source_language,
            )
            normalized_english_text = self.translation_service.normalize_english(english_text)

        clinical_entities = self.normalizer.extract_entities(normalized_text)
        return TranscriptionResponse(
            text=text,
            normalized_text=normalized_text,
            english_text=english_text,
            normalized_english_text=normalized_english_text,
            confidence=None,
            language=source_language,
            source_language=source_language,
            target_language=target_language,
            clinical_entities=clinical_entities,
            entities=clinical_entities,
            warnings=[*stt_warnings, *translation_warnings],
        )
