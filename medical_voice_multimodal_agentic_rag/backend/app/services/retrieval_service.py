from typing import Any

from app.config import get_settings
from app.services.medical_index_service import MedicalLexicalIndexService
from app.services.reranker_service import NeuralRerankerService


MEDICATION_TERMS = {"thuoc", "drug", "dose", "dosage", "lieu", "medication", "insulin", "warfarin", "aspirin"}
HIGH_VALUE_FIELDS = ("section", "source", "source_type", "snippet", "content")
GENERIC_MEDICATION_QUERY_TERMS = {
    "thuoc",
    "dung",
    "lam",
    "gi",
    "cho",
    "nao",
    "sao",
    "the",
    "duoc",
    "voi",
    "cua",
    "bao",
    "nhieu",
    "uong",
}
MEDICATION_SECTION_TYPES = {
    "indications",
    "contraindications",
    "dosage",
    "warnings",
    "adverse_reactions",
    "drug_interactions",
    "treatment",
}
MEDICATION_EVIDENCE_TAGS = {"medication", "dosage", "contraindication", "adverse_event"}


class RetrievalService:
    def __init__(self, index_service: MedicalLexicalIndexService | None = None):
        self.settings = get_settings()
        self.index_service = index_service or MedicalLexicalIndexService()
        self.reranker_service = NeuralRerankerService()

    def search(
        self,
        query: str,
        source_filter: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        if not query.strip():
            return []
        candidate_limit = max(limit * self.settings.rerank_candidate_multiplier, 12)
        results = self.index_service.search(
            query=query,
            source_filter=source_filter,
            limit=candidate_limit,
        )
        if self._is_medication_query(query):
            results = sorted(
                results,
                key=lambda item: self._medication_sort_key(query, item),
                reverse=True,
            )
        return self._rerank_results(query, results, limit)

    def retrieve(self, context_id: str) -> dict[str, Any] | None:
        return self.index_service.retrieve(context_id)

    def search_guidelines(
        self,
        query: str,
        source_filter: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        return self.search(query=query, source_filter=source_filter, limit=limit)

    def search_child_chunks(
        self,
        query: str,
        source_filter: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        return self.search(query=query, source_filter=source_filter, limit=limit)

    def retrieve_section(self, section_id: str) -> dict[str, Any] | None:
        return self.retrieve(section_id)

    def retrieve_parent_chunks(self, parent_id: str) -> dict[str, Any] | None:
        return self.retrieve(parent_id)

    def check_drug_info(self, query: str) -> dict[str, Any]:
        results = self.search(query=query, source_filter=None, limit=8)
        matched_context = self._best_medication_context(query, results)
        if not matched_context:
            return {
                "risk_level": "requires_clinician_or_pharmacist_confirmation",
                "matched_context": None,
                "message": "Thay đổi liều thuốc cần được bác sĩ hoặc dược sĩ có chuyên môn kiểm tra.",
            }
        return {
            "risk_level": "requires_clinician_or_pharmacist_confirmation",
            "matched_context": matched_context,
            "message": "Thay đổi liều thuốc cần được bác sĩ hoặc dược sĩ có chuyên môn kiểm tra.",
        }

    def add_document(
        self,
        document_id: str,
        source: str,
        source_type: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        return self.index_service.upsert_document(
            document_id=document_id,
            source=source,
            source_type=source_type,
            content=content,
            metadata=metadata,
        )

    def delete_document(self, document_id: str) -> bool:
        return self.index_service.delete_document(document_id)

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        return self.index_service.get_document(document_id)

    def list_document_chunks(self, document_id: str, include_content: bool = False) -> list[dict[str, Any]]:
        return self.index_service.list_document_chunks(document_id, include_content=include_content)

    def delete_session_documents(self, conversation_id: str) -> int:
        return self.index_service.delete_documents_by_session(conversation_id)

    def rebuild_index(self) -> dict[str, Any]:
        return self.index_service.rebuild()

    def list_indexed_documents(self) -> list[dict[str, Any]]:
        return self.index_service.list_documents()

    def index_stats(self) -> dict[str, Any]:
        return self.index_service.stats()

    def _is_medication_query(self, query: str) -> bool:
        normalized = query.lower()
        return any(term in normalized for term in MEDICATION_TERMS)

    def _rerank_results(self, query: str, results: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
        if not results:
            return []

        query_terms = self._focus_query_tokens(query)
        query_tokens = set(query_terms or self._tokens(query))
        max_base_score = max((abs(float(item.get("score", 0))) for item in results), default=1.0) or 1.0
        candidates: list[dict[str, Any]] = []

        for original_rank, item in enumerate(results, start=1):
            candidate = dict(item)
            text = self._candidate_text(candidate)
            candidate_tokens = set(self._tokens(text))
            lexical_overlap = self._term_overlap(query_tokens, candidate_tokens)
            phrase_bonus = self._phrase_bonus(query_terms, text)
            base_score = abs(float(candidate.get("score", 0))) / max_base_score
            source_bonus = 0.08 if self._source_mentions_query(query_terms, candidate) else 0.0
            medication_bonus = 0.0
            if self._is_medication_query(query):
                focus_terms = set(query_terms)
                focus_overlap = self._term_overlap(focus_terms, candidate_tokens)
                medication_bonus = 0.24 * focus_overlap
                if focus_terms and focus_overlap == 0:
                    medication_bonus -= 0.12
                if self._is_medication_evidence(candidate):
                    medication_bonus += 0.05
            relevance_score = 0.52 * base_score + 0.34 * lexical_overlap + 0.14 * phrase_bonus + source_bonus + medication_bonus
            candidate["original_rank"] = original_rank
            candidate["rerank_score"] = round(relevance_score, 4)
            candidate["rerank_strategy"] = "medical_lexical_mmr"
            candidate["_rerank_tokens"] = candidate_tokens
            candidates.append(candidate)

        candidates.sort(key=lambda item: item["rerank_score"], reverse=True)
        candidates = self.reranker_service.rerank(query, candidates, limit)
        if not self.settings.use_mmr_reranking:
            return self._strip_rerank_private_fields(candidates[:limit])

        selected: list[dict[str, Any]] = []
        remaining = candidates[:]
        lambda_value = min(max(self.settings.mmr_lambda, 0.0), 1.0)
        while remaining and len(selected) < limit:
            best_index = 0
            best_score = float("-inf")
            for index, item in enumerate(remaining):
                diversity_penalty = max(
                    (self._jaccard(item["_rerank_tokens"], selected_item["_rerank_tokens"]) for selected_item in selected),
                    default=0.0,
                )
                mmr_score = lambda_value * item["rerank_score"] - (1 - lambda_value) * diversity_penalty
                if mmr_score > best_score:
                    best_index = index
                    best_score = mmr_score
            selected_item = remaining.pop(best_index)
            selected_item["mmr_score"] = round(best_score, 4)
            selected.append(selected_item)
        return self._strip_rerank_private_fields(selected)

    def _candidate_text(self, item: dict[str, Any]) -> str:
        return " ".join(str(item.get(field, "")) for field in HIGH_VALUE_FIELDS if item.get(field))

    def _tokens(self, text: str) -> list[str]:
        return self.index_service._tokens(text)

    def _focus_query_tokens(self, query: str) -> list[str]:
        tokens = self._tokens(query)
        if not self._is_medication_query(query):
            return tokens
        focused = [token for token in tokens if token not in GENERIC_MEDICATION_QUERY_TERMS]
        return focused or tokens

    def _phrase_bonus(self, query_terms: list[str], text: str) -> float:
        query_terms = [token for token in query_terms if len(token) > 3]
        if not query_terms:
            return 0.0
        normalized_text = text.lower()
        hits = sum(1 for term in query_terms[:12] if term in normalized_text)
        return hits / min(len(query_terms), 12)

    def _source_mentions_query(self, query_terms: list[str], item: dict[str, Any]) -> bool:
        haystack = " ".join(str(item.get(field, "")).lower() for field in ("source", "section", "source_type"))
        return any(token in haystack for token in query_terms[:8])

    def _jaccard(self, left: set[str], right: set[str]) -> float:
        if not left or not right:
            return 0.0
        return len(left & right) / len(left | right)

    def _term_overlap(self, query_tokens: set[str], candidate_tokens: set[str]) -> float:
        if not query_tokens or not candidate_tokens:
            return 0.0
        return len(query_tokens & candidate_tokens) / len(query_tokens)

    def _medication_sort_key(self, query: str, item: dict[str, Any]) -> tuple[float, int, int, float]:
        return (
            self._focus_term_overlap(query, item),
            1 if self._is_medication_evidence(item) else 0,
            1 if item.get("source_type") in {"local_policy", "guideline"} else 0,
            float(item.get("score", 0)),
        )

    def _focus_term_overlap(self, query: str, item: dict[str, Any]) -> float:
        focus_terms = set(self._focus_query_tokens(query))
        if not focus_terms:
            return 0.0
        candidate_tokens = set(self._tokens(self._candidate_text(item)))
        return self._term_overlap(focus_terms, candidate_tokens)

    def _best_medication_context(self, query: str, results: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not results:
            return None
        ranked = sorted(results, key=lambda item: self._medication_sort_key(query, item), reverse=True)
        exact_match = next((item for item in ranked if self._focus_term_overlap(query, item) > 0), None)
        if exact_match:
            return exact_match
        return next((item for item in ranked if self._is_medication_evidence(item)), ranked[0])

    def _is_medication_evidence(self, item: dict[str, Any]) -> bool:
        section_type = str(item.get("section_type") or "").lower()
        chunk_role = str(item.get("chunk_role") or "").lower()
        tags = {str(tag).lower() for tag in item.get("clinical_tags", [])}
        return (
            section_type in MEDICATION_SECTION_TYPES
            or bool(tags & MEDICATION_EVIDENCE_TAGS)
            or "drug" in chunk_role
            or "medication" in chunk_role
        )

    def _strip_rerank_private_fields(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        cleaned: list[dict[str, Any]] = []
        for item in results:
            visible = dict(item)
            visible["retrieval_score"] = visible.get("score")
            final_score = visible.get("mmr_score", visible.get("rerank_score"))
            if final_score is not None:
                visible["score"] = final_score
            visible.pop("_rerank_tokens", None)
            cleaned.append(visible)
        return cleaned
