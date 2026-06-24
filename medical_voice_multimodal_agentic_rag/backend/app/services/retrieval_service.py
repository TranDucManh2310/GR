from typing import Any

from app.services.medical_index_service import MedicalLexicalIndexService


MEDICATION_TERMS = {"thuoc", "drug", "dose", "dosage", "lieu", "medication", "insulin", "warfarin", "aspirin"}


class RetrievalService:
    def __init__(self, index_service: MedicalLexicalIndexService | None = None):
        self.index_service = index_service or MedicalLexicalIndexService()

    def search(
        self,
        query: str,
        source_filter: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        if not query.strip():
            return []
        results = self.index_service.search(
            query=query,
            source_filter=source_filter,
            limit=max(limit, 8),
        )
        if self._is_medication_query(query):
            results = sorted(
                results,
                key=lambda item: (
                    item.get("source_type") != "local_policy",
                    "medication" not in item.get("section", "").lower(),
                    -float(item.get("score", 0)),
                ),
            )
        return results[:limit]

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
        results = self.search(
            query=f"medication dose pharmacist safety {query}",
            source_filter=None,
            limit=5,
        )
        matched_context = next(
            (item for item in results if item.get("source_type") == "local_policy"),
            results[0] if results else None,
        )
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
