import json
from functools import cached_property

from app.config import get_settings
from app.schemas import EvidenceStatus, GroundingCheck
from app.services.llm_service import LLMService
from app.services.service_errors import ServiceConfigurationError

try:
    from transformers import pipeline
except Exception:  # pragma: no cover - optional production dependency path
    pipeline = None


class GroundingService:
    def __init__(self):
        self.settings = get_settings()
        self.llm_service = LLMService()

    def check(self, answer: str, contexts: list[dict]) -> GroundingCheck:
        if not contexts:
            return GroundingCheck(
                status=EvidenceStatus.insufficient_evidence,
                notes=["Không có context truy xuất để kiểm tra groundedness."],
            )

        if self.settings.require_api_services:
            if not self.settings.use_llm_grounding_verifier:
                raise ServiceConfigurationError(
                    "USE_LLM_GROUNDING_VERIFIER must be true when REQUIRE_API_SERVICES=true."
                )
            llm_check = self._check_with_llm(answer, contexts)
            if llm_check is None:
                raise ServiceConfigurationError("LLM grounding verifier is not configured.")
            return llm_check

        llm_check = self._check_with_llm(answer, contexts)
        if llm_check:
            return llm_check

        nli_check = self._check_with_nli(answer, contexts)
        if nli_check:
            return nli_check

        return self._check_with_heuristic(answer, contexts)

    def _check_with_llm(self, answer: str, contexts: list[dict]) -> GroundingCheck | None:
        if not self.settings.use_llm_grounding_verifier:
            return None
        llm = self.llm_service.get_chat_model(temperature=0.0)
        if llm is None:
            if self.settings.require_api_services:
                raise ServiceConfigurationError("LLM grounding verifier requires a configured LLM API provider.")
            return None

        context_text = self._context_text(contexts)
        prompt = f"""Bạn là bộ kiểm tra groundedness cho trợ lý y tế.

Hãy kiểm tra câu trả lời chỉ dựa trên bằng chứng đã truy xuất.

Trả về JSON hợp lệ với schema:
{{
  "status": "grounded" | "partially_grounded" | "insufficient_evidence",
  "supported_claims": ["..."],
  "unsupported_claims": ["..."],
  "notes": ["..."]
}}

BẰNG CHỨNG:
{context_text}

CÂU TRẢ LỜI:
{answer}
"""
        try:
            response = llm.invoke(prompt)
            raw = response.content if hasattr(response, "content") else str(response)
            data = json.loads(self._extract_json(raw))
            return GroundingCheck(
                status=EvidenceStatus(data.get("status", EvidenceStatus.insufficient_evidence.value)),
                supported_claims=list(data.get("supported_claims", [])),
                unsupported_claims=list(data.get("unsupported_claims", [])),
                notes=[*list(data.get("notes", [])), "Đã kiểm tra bằng LLM grounded verifier."],
            )
        except Exception as exc:
            if self.settings.require_api_services:
                raise ServiceConfigurationError(f"LLM grounding verifier request failed: {type(exc).__name__}") from exc
            return GroundingCheck(
                status=EvidenceStatus.partially_grounded,
                supported_claims=[],
                unsupported_claims=[],
                notes=[f"LLM grounded verifier lỗi, dùng fallback: {type(exc).__name__}"],
            )

    def _check_with_nli(self, answer: str, contexts: list[dict]) -> GroundingCheck | None:
        if not self.settings.use_nli_grounding_verifier or pipeline is None:
            return None
        try:
            verifier = self._nli_pipeline
        except Exception:
            return None

        evidence = self._context_text(contexts, max_chars=3500)
        supported: list[str] = []
        unsupported: list[str] = []
        for claim in self._split_claims(answer):
            try:
                result = verifier(claim, candidate_labels=["supported by evidence", "not supported by evidence"], hypothesis_template="This claim is {}.")
                labels = result.get("labels", [])
                scores = result.get("scores", [])
                top_label = labels[0] if labels else ""
                top_score = scores[0] if scores else 0
                if "supported" in top_label and "not" not in top_label and top_score >= 0.55 and any(token in evidence.lower() for token in claim.lower().split()[:8]):
                    supported.append(claim)
                else:
                    unsupported.append(claim)
            except Exception:
                unsupported.append(claim)

        status = self._status_from_claims(supported, unsupported)
        return GroundingCheck(
            status=status,
            supported_claims=supported,
            unsupported_claims=unsupported,
            notes=["Đã kiểm tra bằng NLI/zero-shot verifier."],
        )

    def _check_with_heuristic(self, answer: str, contexts: list[dict]) -> GroundingCheck:
        snippets = self._context_text(contexts).lower()
        supported: list[str] = []
        unsupported: list[str] = []

        for claim in self._split_claims(answer):
            terms = [token for token in claim.lower().split() if len(token) > 4]
            if terms and any(term in snippets for term in terms[:8]):
                supported.append(claim)
            elif claim:
                unsupported.append(claim)

        return GroundingCheck(
            status=self._status_from_claims(supported, unsupported),
            supported_claims=supported,
            unsupported_claims=unsupported,
            notes=["Fallback heuristic verifier. Cần LLM API hoặc NLI model hoạt động cho production đầy đủ."],
        )

    @cached_property
    def _nli_pipeline(self):
        if pipeline is None:
            raise RuntimeError("transformers pipeline is not installed")
        return pipeline(
            "zero-shot-classification",
            model=self.settings.nli_model,
            model_kwargs={"local_files_only": True},
            tokenizer_kwargs={"local_files_only": True},
        )

    def _context_text(self, contexts: list[dict], max_chars: int = 6000) -> str:
        text = "\n\n".join(
            f"Source: {item.get('source')}\nSection: {item.get('section')}\nContent: {item.get('content') or item.get('snippet')}"
            for item in contexts
        )
        return text[:max_chars]

    def _split_claims(self, answer: str) -> list[str]:
        normalized = answer.replace("\n", " ")
        claims = [part.strip(" -") for part in normalized.split(".") if len(part.strip()) > 12]
        return claims[:12]

    def _status_from_claims(self, supported: list[str], unsupported: list[str]) -> EvidenceStatus:
        if supported and not unsupported:
            return EvidenceStatus.grounded
        if supported and unsupported:
            return EvidenceStatus.partially_grounded
        return EvidenceStatus.insufficient_evidence

    def _extract_json(self, raw: str) -> str:
        start = raw.find("{")
        end = raw.rfind("}")
        if start >= 0 and end > start:
            return raw[start : end + 1]
        return raw
