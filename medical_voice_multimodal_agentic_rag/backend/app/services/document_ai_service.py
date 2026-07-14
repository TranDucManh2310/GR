import asyncio
import base64
from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx
from openai import AsyncOpenAI

try:
    from PIL import Image, ImageOps
except Exception:  # pragma: no cover - required in production, guarded for diagnostics
    Image = None
    ImageOps = None

from app.config import get_settings
from app.services.service_errors import ServiceConfigurationError


class DocumentAIService:
    """API-backed document text extraction for scans and image-like uploads."""

    def __init__(
        self,
        client_factory: Callable[[], Any] | None = None,
        http_client_factory: Callable[[], Any] | None = None,
    ):
        self.settings = get_settings()
        self._client_factory = client_factory
        self._http_client_factory = http_client_factory
        self._aws_client = None

    def provider(self) -> str:
        return self.settings.document_ai_provider.lower().strip()

    def enabled(self) -> bool:
        return self.provider() not in {"none", "off", "disabled", "local"}

    def diagnostics(self) -> dict[str, object]:
        return {
            "provider": self.provider(),
            "api_backed": self.enabled(),
        }

    def missing_config(self) -> list[str]:
        provider = self.provider()
        if provider in {"none", "off", "disabled", "local"}:
            return ["API_DOCUMENT_AI_PROVIDER_REQUIRED"] if self.settings.require_api_services else []
        if provider in {"openai", "openai_document"}:
            missing = []
            if not self.settings.openai_api_key:
                missing.append("OPENAI_API_KEY")
            if not self.settings.openai_document_model:
                missing.append("OPENAI_DOCUMENT_MODEL")
            return missing
        if provider in {"azure_document_intelligence", "azure_document_ai", "azure_read"}:
            missing = []
            if not self.settings.azure_document_intelligence_endpoint:
                missing.append("AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT")
            if not self.settings.azure_document_intelligence_api_key:
                missing.append("AZURE_DOCUMENT_INTELLIGENCE_API_KEY")
            if not self.settings.azure_document_intelligence_model:
                missing.append("AZURE_DOCUMENT_INTELLIGENCE_MODEL")
            return missing
        if provider == "aws_textract":
            missing = []
            if not self.settings.aws_region:
                missing.append("AWS_REGION")
            if not self.settings.aws_access_key_id:
                missing.append("AWS_ACCESS_KEY_ID")
            if not self.settings.aws_secret_access_key:
                missing.append("AWS_SECRET_ACCESS_KEY")
            return missing
        return [f"UNSUPPORTED_DOCUMENT_AI_PROVIDER:{self.settings.document_ai_provider}"]

    async def extract_text(self, content: bytes, filename: str) -> tuple[str, list[str]]:
        if not content:
            return "", []

        provider = self.provider()
        if provider in {"none", "off", "disabled", "local"}:
            return "", []
        if provider in {"openai", "openai_document"}:
            missing = self.missing_config()
            if missing:
                raise ServiceConfigurationError(f"Document AI provider is not configured. Missing: {', '.join(missing)}")
            try:
                text = await self._extract_openai(content, filename)
            except ServiceConfigurationError:
                raise
            except Exception as exc:
                if self.settings.require_api_services:
                    raise ServiceConfigurationError(
                        f"OpenAI document extraction request failed: {type(exc).__name__}"
                    ) from exc
                return "", [f"Document AI failed ({type(exc).__name__}); local parser fallback only."]
            warning = (
                f"Document AI provider: OpenAI/{self.settings.openai_document_model} "
                f"extracted text from {Path(filename).suffix.lower() or 'upload'}."
            )
            return text, [warning] if text.strip() else ["Document AI provider returned no text."]
        if provider in {"azure_document_intelligence", "azure_document_ai", "azure_read"}:
            missing = self.missing_config()
            if missing:
                raise ServiceConfigurationError(f"Document AI provider is not configured. Missing: {', '.join(missing)}")
            try:
                text = await self._extract_azure_document_intelligence(content, filename)
            except ServiceConfigurationError:
                raise
            except Exception as exc:
                if self.settings.require_api_services:
                    raise ServiceConfigurationError(
                        f"Azure Document Intelligence request failed: {type(exc).__name__}"
                    ) from exc
                return "", [f"Document AI failed ({type(exc).__name__}); local parser fallback only."]
            warning = (
                "Document AI provider: Azure Document Intelligence "
                f"({self.settings.azure_document_intelligence_model}) extracted Vietnamese-ready text "
                f"from {Path(filename).suffix.lower() or 'upload'}."
            )
            return text, [warning] if text.strip() else ["Document AI provider returned no text."]
        if provider == "aws_textract":
            missing = self.missing_config()
            if missing:
                raise ServiceConfigurationError(f"Document AI provider is not configured. Missing: {', '.join(missing)}")
            try:
                text = await asyncio.to_thread(self._extract_aws_textract_sync, content)
            except ServiceConfigurationError:
                raise
            except Exception as exc:
                if self.settings.require_api_services:
                    raise ServiceConfigurationError(f"AWS Textract request failed: {type(exc).__name__}") from exc
                return "", [f"Document AI failed ({type(exc).__name__}); local parser fallback only."]
            warning = f"Document AI provider: AWS Textract extracted text from {Path(filename).suffix.lower() or 'upload'}."
            return text, [warning] if text.strip() else ["Document AI provider returned no text."]

        raise ServiceConfigurationError(f"Unsupported DOCUMENT_AI_PROVIDER: {self.settings.document_ai_provider}")

    async def _extract_openai(self, content: bytes, filename: str) -> str:
        client = self._openai_client()
        mime_type = self._content_type(filename)
        if mime_type.startswith("image/"):
            image_data_url = self._openai_image_data_url(content, mime_type)
            document_input = {
                "type": "input_image",
                "image_url": image_data_url,
                "detail": "high",
            }
        else:
            encoded = base64.b64encode(content).decode("ascii")
            document_input = {
                "type": "input_file",
                "filename": Path(filename).name or "document.pdf",
                "file_data": f"data:{mime_type};base64,{encoded}",
            }
            if mime_type == "application/pdf":
                document_input["detail"] = "high"

        response = await client.responses.create(
            model=self.settings.openai_document_model,
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                "Transcribe all readable text from this medical document in natural reading order. "
                                "Preserve Vietnamese diacritics, headings, table rows, medication names, dosages, "
                                "units, page markers, and identifiers exactly when visible. Do not summarize, "
                                "translate, diagnose, infer missing text, or add commentary. Return plain text only."
                            ),
                        },
                        document_input,
                    ],
                }
            ],
        )
        text = str(getattr(response, "output_text", "") or "").strip()
        if not text:
            raise ServiceConfigurationError("OpenAI document extraction returned no text.")
        return text

    def _openai_client(self):
        if self._client_factory is not None:
            return self._client_factory()
        kwargs: dict[str, str] = {"api_key": self.settings.openai_api_key}
        if self.settings.openai_base_url:
            kwargs["base_url"] = self.settings.openai_base_url
        return AsyncOpenAI(**kwargs)

    @staticmethod
    def _openai_image_data_url(content: bytes, mime_type: str) -> str:
        supported = {"image/png", "image/jpeg", "image/webp", "image/gif"}
        if mime_type not in supported:
            if Image is None or ImageOps is None:
                raise ServiceConfigurationError(
                    f"Pillow is required to convert {mime_type} for OpenAI vision input."
                )
            image = ImageOps.exif_transpose(Image.open(BytesIO(content))).convert("RGB")
            output = BytesIO()
            image.save(output, format="PNG")
            content = output.getvalue()
            mime_type = "image/png"
        encoded = base64.b64encode(content).decode("ascii")
        return f"data:{mime_type};base64,{encoded}"

    async def _extract_azure_document_intelligence(self, content: bytes, filename: str) -> str:
        endpoint = self.settings.azure_document_intelligence_endpoint.rstrip("/")
        model = self.settings.azure_document_intelligence_model
        api_version = self.settings.azure_document_intelligence_api_version
        analyze_url = (
            f"{endpoint}/documentintelligence/documentModels/{model}:analyze"
            f"?api-version={api_version}"
        )
        headers = {
            "Ocp-Apim-Subscription-Key": self.settings.azure_document_intelligence_api_key,
            "Content-Type": self._content_type(filename),
        }
        client, owns_client = self._azure_http_client(
            timeout=self.settings.azure_document_intelligence_timeout_seconds
        )
        try:
            response = await client.post(analyze_url, headers=headers, content=content)
            response.raise_for_status()
            operation_location = response.headers.get("operation-location", "")
            if not operation_location:
                raise ServiceConfigurationError("Azure Document Intelligence did not return Operation-Location.")
            if not operation_location.lower().startswith(endpoint.lower()):
                raise ServiceConfigurationError("Azure Document Intelligence returned an unexpected polling endpoint.")

            deadline = asyncio.get_running_loop().time() + self.settings.azure_document_intelligence_timeout_seconds
            while True:
                if asyncio.get_running_loop().time() >= deadline:
                    raise ServiceConfigurationError("Azure Document Intelligence analysis timed out.")
                result_response = await client.get(
                    operation_location,
                    headers={"Ocp-Apim-Subscription-Key": self.settings.azure_document_intelligence_api_key},
                )
                result_response.raise_for_status()
                payload = result_response.json()
                status = str(payload.get("status", "")).lower()
                if status == "succeeded":
                    return self._azure_document_text(payload)
                if status in {"failed", "canceled", "cancelled"}:
                    error = payload.get("error") or {}
                    message = error.get("message") if isinstance(error, dict) else str(error)
                    raise ServiceConfigurationError(
                        f"Azure Document Intelligence analysis {status}: {message or 'unknown error'}"
                    )
                await asyncio.sleep(max(self.settings.azure_document_intelligence_poll_interval_seconds, 0.05))
        finally:
            if owns_client:
                await client.aclose()

    def _azure_http_client(self, *, timeout: float) -> tuple[Any, bool]:
        if self._http_client_factory is not None:
            return self._http_client_factory(), False
        return httpx.AsyncClient(timeout=timeout), True

    @staticmethod
    def _azure_document_text(payload: dict[str, Any]) -> str:
        analyze_result = payload.get("analyzeResult") or {}
        content = str(analyze_result.get("content") or "").strip()
        if content:
            return content
        paragraphs = [
            str(item.get("content") or "").strip()
            for item in analyze_result.get("paragraphs", [])
            if isinstance(item, dict) and item.get("content")
        ]
        if paragraphs:
            return "\n".join(paragraphs)
        lines: list[str] = []
        for page in analyze_result.get("pages", []):
            if not isinstance(page, dict):
                continue
            lines.extend(
                str(line.get("content") or "").strip()
                for line in page.get("lines", [])
                if isinstance(line, dict) and line.get("content")
            )
        return "\n".join(line for line in lines if line)

    @staticmethod
    def _content_type(filename: str) -> str:
        extension = Path(filename).suffix.lower()
        return {
            ".pdf": "application/pdf",
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".tif": "image/tiff",
            ".tiff": "image/tiff",
            ".bmp": "image/bmp",
            ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            ".html": "text/html",
            ".htm": "text/html",
        }.get(extension, "application/octet-stream")

    def _extract_aws_textract_sync(self, content: bytes) -> str:
        client = self._get_aws_client()
        response = client.detect_document_text(Document={"Bytes": content})
        lines = [
            block.get("Text", "").strip()
            for block in response.get("Blocks", [])
            if block.get("BlockType") == "LINE" and block.get("Text")
        ]
        return "\n".join(line for line in lines if line)

    def _get_aws_client(self):
        if self._client_factory is not None:
            return self._client_factory()
        if self._aws_client is not None:
            return self._aws_client
        try:
            import boto3
        except Exception as exc:  # pragma: no cover - optional dependency path
            raise ServiceConfigurationError("boto3 is required for DOCUMENT_AI_PROVIDER=aws_textract.") from exc

        kwargs: dict[str, str] = {"region_name": self.settings.aws_region}
        if self.settings.aws_access_key_id:
            kwargs["aws_access_key_id"] = self.settings.aws_access_key_id
        if self.settings.aws_secret_access_key:
            kwargs["aws_secret_access_key"] = self.settings.aws_secret_access_key
        if self.settings.aws_session_token:
            kwargs["aws_session_token"] = self.settings.aws_session_token
        self._aws_client = boto3.client("textract", **kwargs)
        return self._aws_client
