import asyncio
import re
from collections.abc import Callable
from typing import Any

from app.config import get_settings
from app.services.service_errors import ServiceConfigurationError


class PhiFilterService:
    PHONE_PATTERN = re.compile(r"(?<!\d)(\+?\d[\d\s.-]{7,}\d)(?!\d)")
    EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
    PATIENT_ID_PATTERN = re.compile(
        r"\b(patient\s*id|ma\s*benh\s*nhan|mã\s*bệnh\s*nhân)\s*[:#-]?\s*[\w-]+",
        re.IGNORECASE,
    )

    def __init__(self, client_factory: Callable[[], Any] | None = None):
        self.settings = get_settings()
        self._client_factory = client_factory
        self._aws_client = None

    def provider(self) -> str:
        return self.settings.phi_provider.lower().strip()

    def diagnostics(self) -> dict[str, object]:
        provider = self.provider()
        return {
            "provider": provider,
            "api_backed": provider not in {"none", "off", "disabled", "local", "regex"},
            "confidence_threshold": self.settings.phi_confidence_threshold,
        }

    def missing_config(self) -> list[str]:
        provider = self.provider()
        if provider in {"none", "off", "disabled", "local", "regex"}:
            return ["API_PHI_PROVIDER_REQUIRED"] if self.settings.require_api_services else []
        if provider == "aws_comprehend_medical":
            missing = []
            if not self.settings.aws_region:
                missing.append("AWS_REGION")
            if not self.settings.aws_access_key_id:
                missing.append("AWS_ACCESS_KEY_ID")
            if not self.settings.aws_secret_access_key:
                missing.append("AWS_SECRET_ACCESS_KEY")
            return missing
        return [f"UNSUPPORTED_PHI_PROVIDER:{self.settings.phi_provider}"]

    def redact(self, text: str) -> str:
        redacted = self.EMAIL_PATTERN.sub("[REDACTED_EMAIL]", text)
        redacted = self.PHONE_PATTERN.sub("[REDACTED_PHONE]", redacted)
        redacted = self.PATIENT_ID_PATTERN.sub("[REDACTED_PATIENT_ID]", redacted)
        return redacted

    async def redact_for_ingest(self, text: str) -> tuple[str, list[str]]:
        """Redact PHI before text reaches embedding/reranking providers."""
        if not text.strip():
            return text, []

        provider = self.provider()
        if provider in {"none", "off", "disabled", "local", "regex"}:
            redacted = self.redact(text)
            return redacted, self._rule_warning(text, redacted)
        if provider == "aws_comprehend_medical":
            missing = self.missing_config()
            if missing:
                raise ServiceConfigurationError(f"PHI provider is not configured. Missing: {', '.join(missing)}")
            try:
                redacted, count = await asyncio.to_thread(self._redact_with_aws_sync, text)
            except ServiceConfigurationError:
                raise
            except Exception as exc:
                if self.settings.require_api_services:
                    raise ServiceConfigurationError(
                        f"AWS Comprehend Medical PHI request failed: {type(exc).__name__}"
                    ) from exc
                redacted = self.redact(text)
                return redacted, [
                    f"PHI API failed ({type(exc).__name__}); used regex redaction fallback.",
                    *self._rule_warning(text, redacted),
                ]

            layered = self.redact(redacted)
            warnings = []
            if count:
                warnings.append(f"PHI provider: AWS Comprehend Medical redacted {count} span(s).")
            warnings.extend(self._rule_warning(redacted, layered))
            return layered, warnings

        raise ServiceConfigurationError(f"Unsupported PHI_PROVIDER: {self.settings.phi_provider}")

    def _redact_with_aws_sync(self, text: str) -> tuple[str, int]:
        client = self._get_aws_client()
        spans: list[tuple[int, int, str]] = []
        threshold = self.settings.phi_confidence_threshold

        for offset, chunk in self._chunk_for_comprehend(text):
            response = client.detect_phi(Text=chunk)
            for entity in response.get("Entities", []):
                score = float(entity.get("Score", 0.0) or 0.0)
                begin = entity.get("BeginOffset")
                end = entity.get("EndOffset")
                if begin is None or end is None or score < threshold:
                    continue
                label = self._safe_label(str(entity.get("Type") or "PHI"))
                spans.append((offset + int(begin), offset + int(end), label))

        return self._apply_spans(text, spans), len(spans)

    def _get_aws_client(self):
        if self._client_factory is not None:
            return self._client_factory()
        if self._aws_client is not None:
            return self._aws_client
        try:
            import boto3
        except Exception as exc:  # pragma: no cover - optional dependency path
            raise ServiceConfigurationError("boto3 is required for PHI_PROVIDER=aws_comprehend_medical.") from exc

        kwargs: dict[str, str] = {"region_name": self.settings.aws_region}
        if self.settings.aws_access_key_id:
            kwargs["aws_access_key_id"] = self.settings.aws_access_key_id
        if self.settings.aws_secret_access_key:
            kwargs["aws_secret_access_key"] = self.settings.aws_secret_access_key
        if self.settings.aws_session_token:
            kwargs["aws_session_token"] = self.settings.aws_session_token
        self._aws_client = boto3.client("comprehendmedical", **kwargs)
        return self._aws_client

    def _chunk_for_comprehend(self, text: str, max_chars: int = 18000) -> list[tuple[int, str]]:
        chunks: list[tuple[int, str]] = []
        start = 0
        while start < len(text):
            end = min(start + max_chars, len(text))
            if end < len(text):
                split = text.rfind("\n", start, end)
                if split <= start + max_chars // 2:
                    split = text.rfind(" ", start, end)
                if split > start:
                    end = split
            chunk = text[start:end].strip()
            if chunk:
                leading = len(text[start:end]) - len(text[start:end].lstrip())
                chunks.append((start + leading, chunk))
            start = max(end, start + 1)
        return chunks

    def _apply_spans(self, text: str, spans: list[tuple[int, int, str]]) -> str:
        redacted = text
        for begin, end, label in sorted(spans, key=lambda item: item[0], reverse=True):
            if begin < 0 or end <= begin or begin >= len(redacted):
                continue
            end = min(end, len(redacted))
            redacted = f"{redacted[:begin]}[REDACTED_{label}]{redacted[end:]}"
        return redacted

    def _safe_label(self, label: str) -> str:
        safe = re.sub(r"[^A-Z0-9_]+", "_", label.upper()).strip("_")
        return safe or "PHI"

    def _rule_warning(self, before: str, after: str) -> list[str]:
        if before == after:
            return []
        return ["Regex PHI guard redacted remaining identifier-like text."]
