import asyncio
import re
from collections.abc import Callable
from typing import Any

import httpx
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from app.config import get_settings
from app.services.service_errors import ServiceConfigurationError


class OpenAIPhiEntity(BaseModel):
    text: str = Field(description="Exact sensitive substring copied from the input")
    category: str = Field(description="Short PII or PHI category such as PERSON, ADDRESS, or MEDICAL_RECORD")


class OpenAIPhiResult(BaseModel):
    entities: list[OpenAIPhiEntity] = Field(default_factory=list)


class PhiFilterService:
    PHONE_PATTERN = re.compile(r"(?<!\d)(\+?\d(?:[ \t.-]?\d){8,14})(?!\d)")
    EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
    PATIENT_ID_PATTERN = re.compile(
        r"\b(patient\s*id|m[aã]\s*(b[eệ]nh\s*nh[aâ]n|bn)|s[oố]\s*h[oồ]\s*s[oơ])"
        r"\s*[:#-]?\s*[\w.-]+",
        re.IGNORECASE,
    )
    NATIONAL_ID_PATTERN = re.compile(
        r"\b(cccd|cmnd|c[aă]n\s*c(?:uoc|[ưứ][ơớ]c)(?:\s*c[oô]ng\s*d[aâ]n)?|"
        r"ch(?:ung|[ưứ]ng)\s*minh(?:\s*nh[aâ]n\s*d[aâ]n)?)"
        r"\s*[:#-]?\s*\d(?:[ \t.-]?\d){8,11}\b",
        re.IGNORECASE,
    )
    HEALTH_INSURANCE_PATTERN = re.compile(
        r"\b(bhyt|b[aả]o\s*hi[eể]m\s*y\s*t[eế]|m[aã]\s*th[eẻ]\s*bhyt)"
        r"\s*[:#-]?\s*(?:[A-Z]{2}\d{13}|\d{10,15})\b",
        re.IGNORECASE,
    )
    DATE_OF_BIRTH_PATTERN = re.compile(
        r"\b(ng[aà]y\s*sinh|n[aă]m\s*sinh|date\s*of\s*birth|dob)"
        r"\s*[:#-]?\s*\d{1,4}(?:[./-]\d{1,2}){0,2}",
        re.IGNORECASE,
    )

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
        return self.settings.phi_provider.lower().strip()

    def diagnostics(self) -> dict[str, object]:
        provider = self.provider()
        return {
            "provider": provider,
            "api_backed": provider not in {"none", "off", "disabled", "local", "regex"},
            "confidence_threshold": self.settings.phi_confidence_threshold,
            "language": self.settings.phi_language,
        }

    def missing_config(self) -> list[str]:
        provider = self.provider()
        if provider in {"none", "off", "disabled", "local", "regex"}:
            return ["API_PHI_PROVIDER_REQUIRED"] if self.settings.require_api_services else []
        if provider in {"openai", "openai_phi"}:
            missing = []
            if not self.settings.openai_api_key:
                missing.append("OPENAI_API_KEY")
            if not self.settings.openai_phi_model:
                missing.append("OPENAI_PHI_MODEL")
            return missing
        if provider in {"azure_ai_language", "azure_language", "azure_pii"}:
            missing = []
            if not self.settings.azure_language_endpoint:
                missing.append("AZURE_LANGUAGE_ENDPOINT")
            if not self.settings.azure_language_api_key:
                missing.append("AZURE_LANGUAGE_API_KEY")
            return missing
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
        redacted = self.PATIENT_ID_PATTERN.sub("[REDACTED_PATIENT_ID]", redacted)
        redacted = self.NATIONAL_ID_PATTERN.sub("[REDACTED_NATIONAL_ID]", redacted)
        redacted = self.HEALTH_INSURANCE_PATTERN.sub("[REDACTED_HEALTH_INSURANCE_ID]", redacted)
        redacted = self.DATE_OF_BIRTH_PATTERN.sub("[REDACTED_DATE_OF_BIRTH]", redacted)
        redacted = self.PHONE_PATTERN.sub("[REDACTED_PHONE]", redacted)
        return redacted

    async def redact_for_ingest(self, text: str) -> tuple[str, list[str]]:
        """Redact PII/PHI before text reaches embedding and reranking providers."""
        if not text.strip():
            return text, []

        provider = self.provider()
        if provider in {"none", "off", "disabled", "local", "regex"}:
            redacted = self.redact(text)
            return redacted, self._rule_warning(text, redacted)
        if provider in {"openai", "openai_phi"}:
            missing = self.missing_config()
            if missing:
                raise ServiceConfigurationError(f"PHI provider is not configured. Missing: {', '.join(missing)}")

            # Remove deterministic identifiers before sending the remaining text
            # to the model. OpenAI then detects contextual entities such as names
            # and addresses that are difficult to cover reliably with regexes.
            rule_redacted = self.redact(text)
            try:
                redacted, count = await self._redact_with_openai(rule_redacted)
            except ServiceConfigurationError:
                raise
            except Exception as exc:
                if self.settings.require_api_services:
                    raise ServiceConfigurationError(
                        f"OpenAI PHI detection request failed: {type(exc).__name__}"
                    ) from exc
                return rule_redacted, [
                    f"PHI API failed ({type(exc).__name__}); used regex redaction fallback.",
                    *self._rule_warning(text, rule_redacted),
                ]

            layered = self.redact(redacted)
            warnings = []
            if count:
                warnings.append(f"PHI provider: OpenAI redacted {count} contextual entity value(s).")
            warnings.extend(self._rule_warning(text, rule_redacted))
            warnings.extend(self._rule_warning(redacted, layered))
            return layered, list(dict.fromkeys(warnings))
        if provider in {"azure_ai_language", "azure_language", "azure_pii"}:
            missing = self.missing_config()
            if missing:
                raise ServiceConfigurationError(f"PHI provider is not configured. Missing: {', '.join(missing)}")
            try:
                redacted, count = await self._redact_with_azure(text)
            except ServiceConfigurationError:
                raise
            except Exception as exc:
                if self.settings.require_api_services:
                    raise ServiceConfigurationError(
                        f"Azure AI Language PII request failed: {type(exc).__name__}"
                    ) from exc
                redacted = self.redact(text)
                return redacted, [
                    f"PHI API failed ({type(exc).__name__}); used regex redaction fallback.",
                    *self._rule_warning(text, redacted),
                ]

            layered = self.redact(redacted)
            warnings = []
            if count:
                warnings.append(f"PHI provider: Azure AI Language redacted {count} span(s).")
            warnings.extend(self._rule_warning(redacted, layered))
            return layered, warnings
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

    async def _redact_with_openai(self, text: str) -> tuple[str, int]:
        client = self._openai_client()
        entities: list[OpenAIPhiEntity] = []
        for _offset, chunk in self._chunk_text(text, max_chars=12000):
            response = await client.responses.parse(
                model=self.settings.openai_phi_model,
                input=[
                    {
                        "role": "system",
                        "content": (
                            "Detect personally identifiable information and protected health information in Vietnamese "
                            "or English medical text. Return only exact substrings that occur verbatim in the input. "
                            "Include patient/person names, addresses, organizations when identifying a patient, dates "
                            "linked to a person, account or record identifiers, and other contextual identifiers. "
                            "Do not return existing [REDACTED_*] placeholders, generic medical terms, diagnoses, "
                            "medications, dosages, or ordinary non-identifying dates."
                        ),
                    },
                    {"role": "user", "content": chunk},
                ],
                text_format=OpenAIPhiResult,
            )
            parsed = response.output_parsed
            if parsed is None:
                raise ServiceConfigurationError("OpenAI PHI detection returned no structured output.")
            entities.extend(parsed.entities)

        redacted = text
        applied = 0
        unique_entities = {
            (entity.text.strip(), self._safe_label(entity.category))
            for entity in entities
            if entity.text.strip() and not entity.text.strip().startswith("[REDACTED_")
        }
        for value, label in sorted(unique_entities, key=lambda item: len(item[0]), reverse=True):
            pattern = re.compile(re.escape(value), re.IGNORECASE)
            redacted, replacements = pattern.subn(f"[REDACTED_{label}]", redacted)
            applied += replacements
        return redacted, applied

    def _openai_client(self):
        if self._client_factory is not None:
            return self._client_factory()
        kwargs: dict[str, str] = {"api_key": self.settings.openai_api_key}
        if self.settings.openai_base_url:
            kwargs["base_url"] = self.settings.openai_base_url
        return AsyncOpenAI(**kwargs)

    async def _redact_with_azure(self, text: str) -> tuple[str, int]:
        endpoint = self.settings.azure_language_endpoint.rstrip("/")
        url = f"{endpoint}/language/:analyze-text?api-version={self.settings.azure_language_api_version}"
        headers = {
            "Ocp-Apim-Subscription-Key": self.settings.azure_language_api_key,
            "Content-Type": "application/json",
        }
        chunks = self._chunk_text(text, max_chars=4500)
        spans: list[tuple[int, int, str]] = []
        threshold = self.settings.phi_confidence_threshold
        client, owns_client = self._azure_http_client(timeout=self.settings.azure_language_timeout_seconds)
        try:
            for batch_start in range(0, len(chunks), 5):
                batch = chunks[batch_start : batch_start + 5]
                documents = [
                    {"id": str(index), "language": self.settings.phi_language, "text": chunk}
                    for index, (_, chunk) in enumerate(batch)
                ]
                parameters: dict[str, str] = {"modelVersion": "latest"}
                if self.settings.azure_language_pii_domain.strip():
                    parameters["domain"] = self.settings.azure_language_pii_domain.strip()
                response = await client.post(
                    url,
                    headers=headers,
                    json={
                        "kind": "PiiEntityRecognition",
                        "parameters": parameters,
                        "analysisInput": {"documents": documents},
                    },
                )
                response.raise_for_status()
                results = (response.json().get("results") or {})
                errors = results.get("errors") or []
                if errors:
                    messages = []
                    for item in errors:
                        error = item.get("error") if isinstance(item, dict) else None
                        messages.append(str((error or {}).get("message") or item))
                    raise ServiceConfigurationError(
                        f"Azure AI Language rejected a document: {'; '.join(messages)}"
                    )
                for document in results.get("documents", []):
                    try:
                        local_index = int(document.get("id", "-1"))
                        base_offset, chunk = batch[local_index]
                    except (ValueError, IndexError, TypeError) as exc:
                        raise ServiceConfigurationError(
                            "Azure AI Language returned an unknown document id."
                        ) from exc
                    for entity in document.get("entities", []):
                        score = float(entity.get("confidenceScore", 0.0) or 0.0)
                        offset = entity.get("offset")
                        length = entity.get("length")
                        if offset is None or length is None or score < threshold:
                            continue
                        begin = base_offset + int(offset)
                        end = begin + int(length)
                        if end > base_offset + len(chunk):
                            continue
                        label = self._safe_label(str(entity.get("category") or "PII"))
                        spans.append((begin, end, label))
        finally:
            if owns_client:
                await client.aclose()

        return self._apply_spans(text, spans), len(spans)

    def _azure_http_client(self, *, timeout: float) -> tuple[Any, bool]:
        if self._http_client_factory is not None:
            return self._http_client_factory(), False
        return httpx.AsyncClient(timeout=timeout), True

    def _redact_with_aws_sync(self, text: str) -> tuple[str, int]:
        client = self._get_aws_client()
        spans: list[tuple[int, int, str]] = []
        threshold = self.settings.phi_confidence_threshold

        for offset, chunk in self._chunk_text(text, max_chars=18000):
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

    def _chunk_text(self, text: str, max_chars: int) -> list[tuple[int, str]]:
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
            raw_chunk = text[start:end]
            chunk = raw_chunk.strip()
            if chunk:
                leading = len(raw_chunk) - len(raw_chunk.lstrip())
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
        return safe or "PII"

    def _rule_warning(self, before: str, after: str) -> list[str]:
        if before == after:
            return []
        return ["Regex PII/PHI guard redacted remaining identifier-like text."]
