import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.services.service_errors import ServiceConfigurationError


class DocumentAIService:
    """API-backed document text extraction for scans and image-like uploads."""

    def __init__(self, client_factory: Callable[[], Any] | None = None):
        self.settings = get_settings()
        self._client_factory = client_factory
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
