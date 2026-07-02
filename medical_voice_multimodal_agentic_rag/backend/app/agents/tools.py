from langchain_core.tools import tool

from app.schemas import Citation
from app.services.grounding_service import GroundingService
from app.services.retrieval_service import RetrievalService
from app.services.runtime_services import retrieval_service as shared_retrieval_service


class MedicalToolFactory:
    def __init__(self, retrieval_service: RetrievalService | None = None):
        self.retrieval_service = retrieval_service or shared_retrieval_service
        self.grounding_service = GroundingService()

    def create_tools(self) -> list:
        # A small set of DISTINCT actions the agent actually chooses between:
        # semantic search (repeatable for multi-hop / query reformulation),
        # parent-context expansion, and drug-safety lookup. Redundant aliases
        # (search_guidelines/retrieve_section) and trivial/duplicate helpers
        # (summarize_patient_context/grounded_answer_verifier) are intentionally
        # not exposed to the LLM to keep tool selection meaningful.
        return [
            tool("search_child_chunks")(self.search_child_chunks),
            tool("retrieve_parent_chunks")(self.retrieve_parent_chunks),
            tool("check_drug_info")(self.check_drug_info),
        ]

    def search_guidelines(self, query: str, source_filter: str | None = None, limit: int = 5) -> str:
        """Search guideline and policy chunks in the medical knowledge base."""
        results = self.retrieval_service.search_guidelines(
            query=query,
            source_filter=source_filter,
            limit=limit,
        )
        if not results:
            return "NO_RELEVANT_GUIDELINES"
        return "\n\n".join(
            [
                f"Section ID: {item['id']}\n"
                f"Source: {item['source']}\n"
                f"Snippet: {item['snippet']}"
                for item in results
            ]
        )

    def search_child_chunks(self, query: str, source_filter: str | None = None, limit: int = 5) -> str:
        """Tìm kiếm ngữ nghĩa các đoạn bằng chứng y tế liên quan tới truy vấn.
        Được phép gọi NHIỀU LẦN với truy vấn diễn đạt lại hoặc làm hẹp để đào sâu
        hoặc bao phủ thêm khía cạnh (multi-hop). Trả về các đoạn con kèm Parent ID."""
        results = self.retrieval_service.search_child_chunks(
            query=query,
            source_filter=source_filter,
            limit=limit,
        )
        if not results:
            return "NO_RELEVANT_CHUNKS"
        return "\n\n".join(
            [
                f"Parent ID: {item.get('parent_id')}\n"
                f"Child ID: {item.get('child_id') or item.get('id')}\n"
                f"File Name: {item['source']}\n"
                f"Score: {item.get('score')}\n"
                f"Content: {item['snippet']}"
                for item in results
            ]
        )

    def retrieve_section(self, section_id: str) -> str:
        """Retrieve a full medical section by section ID."""
        context = self.retrieval_service.retrieve_section(section_id)
        if not context:
            return "NO_MEDICAL_SECTION"
        citation = Citation(**context["citation"])
        return (
            f"Source: {citation.source}\n"
            f"Section: {citation.section or 'n/a'}\n"
            f"Page: {citation.page or 'n/a'}\n"
            f"Content: {context['content']}"
        )

    def retrieve_parent_chunks(self, parent_id: str) -> str:
        """Lấy toàn bộ ngữ cảnh cha (đoạn đầy đủ) cho một Parent ID lấy từ
        search_child_chunks, khi cần chi tiết hơn đoạn trích ngắn."""
        context = self.retrieval_service.retrieve_parent_chunks(parent_id)
        if not context:
            return "NO_PARENT_DOCUMENT"
        return (
            f"Parent ID: {context.get('parent_id') or context.get('id')}\n"
            f"File Name: {context['source']}\n"
            f"Section: {context.get('section') or 'n/a'}\n"
            f"Content: {context['content']}"
        )

    def check_drug_info(self, query: str) -> str:
        """Tra cứu thông tin an toàn thuốc (mức nguy cơ, cảnh báo) cho một thuốc
        hoặc câu hỏi liên quan tới thuốc/liều."""
        result = self.retrieval_service.check_drug_info(query)
        evidence = (result.get("matched_context") or {}).get("snippet", "Không tìm thấy bằng chứng cụ thể.")
        return (
            f"Risk: {result['risk_level']}\n"
            f"Message: {result['message']}\n"
            f"Evidence: {evidence}"
        )

    def summarize_patient_context(self, transcript_or_note: str) -> str:
        """Summarize patient-provided context without storing identifiers."""
        compact = " ".join(transcript_or_note.split())[:800]
        return f"PATIENT_CONTEXT_SUMMARY: {compact}"

    def grounded_answer_verifier(self, answer: str, contexts: list[dict] | None = None) -> str:
        """Verify whether the answer is supported by retrieved context."""
        check = self.grounding_service.check(answer=answer, contexts=contexts or [])
        return check.model_dump_json()
