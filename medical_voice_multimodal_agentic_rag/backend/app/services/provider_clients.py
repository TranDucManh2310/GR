import asyncio
import html
from pathlib import Path
from typing import Any

import httpx
from openai import AsyncAzureOpenAI, AsyncOpenAI

from app.config import get_settings
from app.services.service_errors import ServiceConfigurationError


class ProviderClients:
    """API-backed SOTA providers for STT, medical translation, and vision."""

    def __init__(self):
        self.settings = get_settings()

    def require(self, value: str, name: str) -> str:
        if not value:
            raise ServiceConfigurationError(f"{name} is required for the selected provider.")
        return value

    def openai_client(self) -> AsyncOpenAI:
        api_key = self.require(self.settings.openai_api_key, "OPENAI_API_KEY")
        kwargs: dict[str, Any] = {"api_key": api_key}
        if self.settings.openai_base_url:
            kwargs["base_url"] = self.settings.openai_base_url
        return AsyncOpenAI(**kwargs)

    def _openai_completion_limit_param(self, model: str, max_tokens: int) -> dict[str, int]:
        normalized = model.lower()
        if normalized.startswith("gpt-5") or normalized.startswith("o"):
            return {"max_completion_tokens": max_tokens}
        return {"max_tokens": max_tokens}

    def _openai_temperature_param(self, model: str, temperature: float = 0) -> dict[str, float]:
        # gpt-5.x and o-series reasoning models only support the default temperature (1).
        normalized = model.lower()
        if normalized.startswith("gpt-5") or normalized.startswith("o"):
            return {}
        return {"temperature": temperature}

    def azure_openai_client(self) -> AsyncAzureOpenAI:
        return AsyncAzureOpenAI(
            api_key=self.require(self.settings.azure_openai_api_key, "AZURE_OPENAI_API_KEY"),
            azure_endpoint=self.require(self.settings.azure_openai_endpoint, "AZURE_OPENAI_ENDPOINT"),
            api_version=self.settings.azure_openai_api_version,
        )

    async def transcribe_audio(self, audio_bytes: bytes, filename: str) -> tuple[str, str | None, list[str]]:
        provider = self.settings.stt_provider.lower()
        if provider == "openai":
            return await self._stt_openai(audio_bytes, filename)
        if provider == "deepgram":
            return await self._stt_deepgram(audio_bytes)
        if provider == "assemblyai":
            return await self._stt_assemblyai(audio_bytes)
        if provider == "azure_speech":
            return await self._stt_azure(audio_bytes, filename)
        raise ServiceConfigurationError(f"Unsupported STT_PROVIDER: {self.settings.stt_provider}")

    async def translate_to_english(self, text: str, source_language: str | None = None) -> tuple[str, list[str]]:
        provider = self.settings.translation_provider.lower()
        if provider == "openai":
            return await self._translate_openai(text, source_language)
        if provider == "deepl":
            return await self._translate_deepl(text, source_language)
        if provider == "google_translate":
            return await self._translate_google(text, source_language)
        if provider == "azure_translator":
            return await self._translate_azure(text, source_language)
        raise ServiceConfigurationError(f"Unsupported TRANSLATION_PROVIDER: {self.settings.translation_provider}")

    async def describe_medical_image(self, image_base64: str, image_mime_type: str, user_question: str) -> str:
        provider = self.settings.vision_provider.lower()
        if provider == "openai":
            return await self._vision_openai(image_base64, image_mime_type, user_question)
        if provider == "anthropic":
            return await self._vision_anthropic(image_base64, image_mime_type, user_question)
        if provider == "gemini":
            return await self._vision_gemini(image_base64, image_mime_type, user_question)
        if provider == "azure_openai":
            return await self._vision_azure_openai(image_base64, image_mime_type, user_question)
        raise ServiceConfigurationError(f"Unsupported VISION_PROVIDER: {self.settings.vision_provider}")

    async def _stt_openai(self, audio_bytes: bytes, filename: str) -> tuple[str, str | None, list[str]]:
        client = self.openai_client()
        transcription = await client.audio.transcriptions.create(
            file=(filename, audio_bytes),
            model=self.settings.stt_model,
            language=self.settings.default_stt_language,
            prompt=(
                "Ngữ cảnh y tế tiếng Việt, có thể lẫn thuật ngữ tiếng Anh. "
                "Phiên âm nguyên văn theo đúng lời nói, không diễn giải, không thêm hay bớt từ. "
                "Giữ chính xác tên thuốc (paracetamol, ibuprofen...), liều lượng, đơn vị, triệu chứng, xét nghiệm."
            ),
            response_format="json",
            temperature=0,
        )
        return getattr(transcription, "text", "") or "", self.settings.default_stt_language, [
            f"STT provider: OpenAI/{self.settings.stt_model}"
        ]

    async def _stt_deepgram(self, audio_bytes: bytes) -> tuple[str, str | None, list[str]]:
        api_key = self.require(self.settings.deepgram_api_key, "DEEPGRAM_API_KEY")
        params = {
            "model": self.settings.deepgram_model,
            "language": self.settings.default_stt_language,
            "smart_format": "true",
            "punctuate": "true",
            "diarize": "false",
        }
        headers = {"Authorization": f"Token {api_key}", "Content-Type": "application/octet-stream"}
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(
                "https://api.deepgram.com/v1/listen",
                params=params,
                headers=headers,
                content=audio_bytes,
            )
            response.raise_for_status()
            data = response.json()
        transcript = data.get("results", {}).get("channels", [{}])[0].get("alternatives", [{}])[0].get("transcript", "")
        language = data.get("metadata", {}).get("detected_language") or self.settings.default_stt_language
        return transcript, language, [f"STT provider: Deepgram/{self.settings.deepgram_model}"]

    async def _stt_assemblyai(self, audio_bytes: bytes) -> tuple[str, str | None, list[str]]:
        api_key = self.require(self.settings.assemblyai_api_key, "ASSEMBLYAI_API_KEY")
        headers = {"Authorization": api_key}
        async with httpx.AsyncClient(timeout=180) as client:
            upload = await client.post("https://api.assemblyai.com/v2/upload", headers=headers, content=audio_bytes)
            upload.raise_for_status()
            audio_url = upload.json()["upload_url"]
            transcript_request = await client.post(
                "https://api.assemblyai.com/v2/transcript",
                headers=headers,
                json={
                    "audio_url": audio_url,
                    "speech_model": self.settings.assemblyai_speech_model,
                    "language_code": self.settings.default_stt_language,
                },
            )
            transcript_request.raise_for_status()
            transcript_id = transcript_request.json()["id"]
            for _ in range(90):
                status_response = await client.get(f"https://api.assemblyai.com/v2/transcript/{transcript_id}", headers=headers)
                status_response.raise_for_status()
                data = status_response.json()
                if data.get("status") == "completed":
                    return data.get("text", ""), data.get("language_code"), [
                        f"STT provider: AssemblyAI/{self.settings.assemblyai_speech_model}"
                    ]
                if data.get("status") == "error":
                    raise ServiceConfigurationError(f"AssemblyAI transcription failed: {data.get('error')}")
                await asyncio.sleep(2)
        raise ServiceConfigurationError("AssemblyAI transcription timed out.")

    async def _stt_azure(self, audio_bytes: bytes, filename: str) -> tuple[str, str | None, list[str]]:
        key = self.require(self.settings.azure_speech_key, "AZURE_SPEECH_KEY")
        region = self.settings.azure_speech_region
        endpoint = self.settings.azure_speech_endpoint or (
            f"https://{region}.stt.speech.microsoft.com/speech/recognition/conversation/cognitiveservices/v1"
            if region
            else ""
        )
        endpoint = self.require(endpoint, "AZURE_SPEECH_ENDPOINT or AZURE_SPEECH_REGION")
        params = {"language": self._azure_locale(self.settings.default_stt_language)}
        headers = {
            "Ocp-Apim-Subscription-Key": key,
            "Content-Type": self._audio_content_type(filename),
        }
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(endpoint, params=params, headers=headers, content=audio_bytes)
            response.raise_for_status()
            data = response.json()
        return data.get("DisplayText", ""), params["language"], ["STT provider: Azure Speech"]

    async def _translate_openai(self, text: str, source_language: str | None) -> tuple[str, list[str]]:
        client = self.openai_client()
        response = await client.chat.completions.create(
            model=self.settings.translation_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Bạn là hệ thống dịch máy y khoa. Dịch transcript y tế sang tiếng Anh chuẩn lâm sàng. "
                        "Giữ nguyên tên thuốc, đơn vị liều, xét nghiệm, viết tắt y khoa và số liệu. "
                        "Không thêm chẩn đoán hoặc thông tin không có trong văn bản gốc. Chỉ trả về bản dịch tiếng Anh."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Source language: {source_language or 'auto'}\nMedical transcript:\n{text}",
                },
            ],
            **self._openai_temperature_param(self.settings.translation_model),
        )
        return (response.choices[0].message.content or "").strip(), [
            f"Translation provider: OpenAI/{self.settings.translation_model}"
        ]

    async def _translate_deepl(self, text: str, source_language: str | None) -> tuple[str, list[str]]:
        api_key = self.require(self.settings.deepl_api_key, "DEEPL_API_KEY")
        data = {"text": text, "target_lang": "EN-US", "preserve_formatting": "1"}
        if source_language:
            data["source_lang"] = source_language.split("-")[0].upper()
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                self.settings.deepl_api_url,
                headers={"Authorization": f"DeepL-Auth-Key {api_key}"},
                data=data,
            )
            response.raise_for_status()
            payload = response.json()
        return payload["translations"][0]["text"], ["Translation provider: DeepL"]

    async def _translate_google(self, text: str, source_language: str | None) -> tuple[str, list[str]]:
        api_key = self.require(self.settings.google_translate_api_key, "GOOGLE_TRANSLATE_API_KEY")
        body = {"q": text, "target": "en", "format": "text"}
        if source_language:
            body["source"] = source_language.split("-")[0]
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                "https://translation.googleapis.com/language/translate/v2",
                params={"key": api_key},
                json=body,
            )
            response.raise_for_status()
            payload = response.json()
        translated = payload["data"]["translations"][0]["translatedText"]
        return html.unescape(translated), ["Translation provider: Google Cloud Translation"]

    async def _translate_azure(self, text: str, source_language: str | None) -> tuple[str, list[str]]:
        key = self.require(self.settings.azure_translator_key, "AZURE_TRANSLATOR_KEY")
        params = {"api-version": "3.0", "to": "en"}
        if source_language:
            params["from"] = source_language.split("-")[0]
        headers = {"Ocp-Apim-Subscription-Key": key, "Content-Type": "application/json"}
        if self.settings.azure_translator_region:
            headers["Ocp-Apim-Subscription-Region"] = self.settings.azure_translator_region
        url = f"{self.settings.azure_translator_endpoint.rstrip('/')}/translate"
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(url, params=params, headers=headers, json=[{"text": text}])
            response.raise_for_status()
            payload = response.json()
        return payload[0]["translations"][0]["text"], ["Translation provider: Azure Translator"]

    async def _vision_openai(self, image_base64: str, image_mime_type: str, user_question: str) -> str:
        client = self.openai_client()
        response = await client.chat.completions.create(
            model=self.settings.vision_model,
            messages=[
                {"role": "system", "content": self._vision_instructions()},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_question},
                        {"type": "image_url", "image_url": {"url": self._data_url(image_base64, image_mime_type)}},
                    ],
                },
            ],
            **self._openai_temperature_param(self.settings.vision_model),
            **self._openai_completion_limit_param(self.settings.vision_model, 1200),
        )
        return (response.choices[0].message.content or "").strip()

    async def _vision_anthropic(self, image_base64: str, image_mime_type: str, user_question: str) -> str:
        api_key = self.require(self.settings.anthropic_api_key, "ANTHROPIC_API_KEY")
        body = {
            "model": self.settings.anthropic_model,
            "max_tokens": 1200,
            "system": self._vision_instructions(),
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_question},
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": image_mime_type, "data": image_base64},
                        },
                    ],
                }
            ],
        }
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json=body,
            )
            response.raise_for_status()
            payload = response.json()
        return "\n".join(part.get("text", "") for part in payload.get("content", []) if part.get("type") == "text").strip()

    async def _vision_gemini(self, image_base64: str, image_mime_type: str, user_question: str) -> str:
        api_key = self.require(self.settings.gemini_api_key, "GEMINI_API_KEY")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.settings.gemini_model}:generateContent"
        body = {
            "contents": [
                {
                    "parts": [
                        {"text": f"{self._vision_instructions()}\n\nCâu hỏi: {user_question}"},
                        {"inline_data": {"mime_type": image_mime_type, "data": image_base64}},
                    ]
                }
            ]
        }
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(url, params={"key": api_key}, json=body)
            response.raise_for_status()
            payload = response.json()
        return payload.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "").strip()

    async def _vision_azure_openai(self, image_base64: str, image_mime_type: str, user_question: str) -> str:
        client = self.azure_openai_client()
        deployment = self.require(self.settings.azure_openai_vision_deployment, "AZURE_OPENAI_VISION_DEPLOYMENT")
        response = await client.chat.completions.create(
            model=deployment,
            messages=[
                {"role": "system", "content": self._vision_instructions()},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_question},
                        {"type": "image_url", "image_url": {"url": self._data_url(image_base64, image_mime_type)}},
                    ],
                },
            ],
            temperature=0,
        )
        return (response.choices[0].message.content or "").strip()

    def _vision_instructions(self) -> str:
        return (
            "Bạn là mô hình thị giác hỗ trợ y tế. Mô tả khách quan nội dung ảnh/tài liệu y tế, "
            "trích xuất chữ nếu có, nêu quan sát có thể hỗ trợ truy xuất tài liệu. "
            "Không chẩn đoán chắc chắn, không đề xuất điều trị, và nêu giới hạn nếu ảnh không đủ rõ."
        )

    def _data_url(self, image_base64: str, image_mime_type: str) -> str:
        return f"data:{image_mime_type};base64,{image_base64}"

    def _audio_content_type(self, filename: str) -> str:
        suffix = Path(filename).suffix.lower()
        return {
            ".wav": "audio/wav",
            ".mp3": "audio/mpeg",
            ".m4a": "audio/mp4",
            ".ogg": "audio/ogg",
            ".flac": "audio/flac",
            ".webm": "audio/webm",
        }.get(suffix, "audio/wav")

    def _azure_locale(self, language: str) -> str:
        return {"vi": "vi-VN", "en": "en-US"}.get(language.lower(), language)
