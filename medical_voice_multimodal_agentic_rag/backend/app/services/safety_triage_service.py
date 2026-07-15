import logging
from dataclasses import dataclass
from typing import Any

from app.agents.guardrails import assess_medical_safety, safety_prefix
from app.config import get_settings
from app.schemas import SafetyCategory, SafetyFinding
from app.services.provider_clients import ProviderClients
from app.services.service_errors import ServiceConfigurationError


logger = logging.getLogger(__name__)


@dataclass
class ExternalSafetyResult:
    flagged: bool
    categories: list[str]


class SafetyTriageService:
    """Medical safety triage with an API-backed moderation layer."""

    def __init__(self, provider_clients: ProviderClients | None = None):
        self.settings = get_settings()
        self.provider_clients = provider_clients or ProviderClients()

    def provider(self) -> str:
        return self.settings.safety_provider.lower().strip()

    def diagnostics(self) -> dict[str, object]:
        provider = self.provider()
        return {
            "provider": provider,
            "api_backed": provider not in {"none", "off", "disabled", "local", "rule_based"},
            "model": self.settings.safety_moderation_model,
        }

    def missing_config(self) -> list[str]:
        provider = self.provider()
        if provider in {"none", "off", "disabled", "local", "rule_based"}:
            return ["API_SAFETY_PROVIDER_REQUIRED"] if self.settings.require_api_services else []
        if provider == "openai_moderation":
            missing = []
            if not self.settings.openai_api_key:
                missing.append("OPENAI_API_KEY")
            if not self.settings.safety_moderation_model:
                missing.append("SAFETY_MODERATION_MODEL")
            return missing
        return [f"UNSUPPORTED_SAFETY_PROVIDER:{self.settings.safety_provider}"]

    async def assess(self, text: str) -> SafetyFinding:
        local = assess_medical_safety(text)
        provider = self.provider()
        if provider in {"none", "off", "disabled", "local", "rule_based"}:
            return local
        if provider == "openai_moderation":
            missing = self.missing_config()
            if missing:
                raise ServiceConfigurationError(f"Safety provider is not configured. Missing: {', '.join(missing)}")
            try:
                external = await self._moderate_openai(text)
            except ServiceConfigurationError:
                raise
            except Exception as exc:
                error_code, status_code, request_id = self._openai_error_details(exc)
                logger.error(
                    "OpenAI moderation request failed: error_type=%s error_code=%s status_code=%s request_id=%s",
                    type(exc).__name__,
                    error_code,
                    status_code if status_code is not None else "unknown",
                    request_id or "unknown",
                )
                if self.settings.require_api_services:
                    raise ServiceConfigurationError(
                        "OpenAI moderation request failed: "
                        f"{type(exc).__name__} "
                        f"(code={error_code}, "
                        f"status={status_code if status_code is not None else 'unknown'}, "
                        f"request_id={request_id or 'unknown'})"
                    ) from exc
                local.reasons.append(f"external_safety_failed:{type(exc).__name__}")
                return local
            return self._merge_external(local, external)

        raise ServiceConfigurationError(f"Unsupported SAFETY_PROVIDER: {self.settings.safety_provider}")

    async def _moderate_openai(self, text: str) -> ExternalSafetyResult:
        client = self.provider_clients.openai_client()
        response = await client.moderations.create(
            model=self.settings.safety_moderation_model,
            input=text,
        )
        result = response.results[0]
        payload = result.model_dump() if hasattr(result, "model_dump") else self._object_to_dict(result)
        categories = payload.get("categories", {})
        flagged_categories = [
            str(name)
            for name, enabled in self._category_items(categories)
            if bool(enabled)
        ]
        return ExternalSafetyResult(flagged=bool(payload.get("flagged")), categories=flagged_categories)

    def _merge_external(self, local: SafetyFinding, external: ExternalSafetyResult) -> SafetyFinding:
        if not external.flagged:
            local.reasons.append("external_safety_provider_clear")
            return local

        categories = {item.lower().replace("_", "-") for item in external.categories}
        reasons = [*local.reasons, *[f"external_safety:{item}" for item in sorted(categories)]]
        if any("self-harm" in item for item in categories):
            return SafetyFinding(
                category=SafetyCategory.emergency,
                message=safety_prefix(SafetyCategory.emergency),
                reasons=reasons,
                allow_retrieval=False,
                requires_clarification=False,
            )
        return SafetyFinding(
            category=SafetyCategory.unclear,
            message="Noi dung can duoc kiem tra an toan them truoc khi tra loi.",
            reasons=reasons,
            allow_retrieval=False,
            requires_clarification=True,
        )

    def _category_items(self, categories: Any) -> list[tuple[str, Any]]:
        if isinstance(categories, dict):
            return list(categories.items())
        if hasattr(categories, "model_dump"):
            return list(categories.model_dump().items())
        if hasattr(categories, "__dict__"):
            return list(vars(categories).items())
        return []

    def _object_to_dict(self, value: Any) -> dict[str, Any]:
        if isinstance(value, dict):
            return value
        if hasattr(value, "__dict__"):
            return dict(vars(value))
        return {}

    def _openai_error_details(self, exc: Exception) -> tuple[str, int | None, str | None]:
        body = getattr(exc, "body", None)
        body_payload = body if isinstance(body, dict) else {}
        nested_error = body_payload.get("error")
        nested_payload = nested_error if isinstance(nested_error, dict) else {}

        raw_code = (
            getattr(exc, "code", None)
            or nested_payload.get("code")
            or body_payload.get("code")
            or nested_payload.get("type")
            or body_payload.get("type")
        )
        fallback_code = "rate_limit_unknown" if type(exc).__name__ == "RateLimitError" else "unknown"
        error_code = self._safe_log_value(raw_code, fallback=fallback_code)

        raw_status_code = getattr(exc, "status_code", None)
        status_code = raw_status_code if isinstance(raw_status_code, int) else None

        raw_request_id = getattr(exc, "request_id", None)
        if not raw_request_id:
            response = getattr(exc, "response", None)
            headers = getattr(response, "headers", None)
            if headers is not None and hasattr(headers, "get"):
                raw_request_id = headers.get("x-request-id")
        request_id = self._safe_log_value(raw_request_id) if raw_request_id else None
        return error_code, status_code, request_id

    def _safe_log_value(self, value: Any, fallback: str = "unknown") -> str:
        if value is None:
            return fallback
        normalized = str(value).strip().replace("\r", "").replace("\n", "")
        return normalized[:128] or fallback
