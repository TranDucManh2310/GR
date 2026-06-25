from pathlib import Path

from app.schemas import DocumentSource, SourceType
from app.services.retrieval_service import RetrievalService


HIDDEN_DEMO_SOURCES = {
    "demo_medical_reference.md",
    "demo_medication_safety.md",
}


class DocumentService:
    def __init__(self, retrieval_service: RetrievalService | None = None):
        self.retrieval_service = retrieval_service or RetrievalService()

    def list_sources(self) -> list[DocumentSource]:
        sources: list[DocumentSource] = []
        seen: set[str] = set()

        for document in self.retrieval_service.list_indexed_documents():
            source = document.get("source", "unknown")
            if source in HIDDEN_DEMO_SOURCES:
                continue
            source_key = self._source_key(source)
            if source_key in seen:
                continue
            seen.add(source_key)
            sources.append(
                DocumentSource(
                    id=str(document.get("id") or source_key),
                    name=source,
                    source_type=self._source_type(document.get("source_type")),
                    indexed=True,
                    path=source,
                )
            )

        raw_root = Path(__file__).resolve().parents[3] / "data" / "raw"
        if raw_root.exists():
            for child in raw_root.iterdir():
                source_key = self._source_key(child.name)
                if child.is_dir() and child.name != "_archives" and source_key not in seen:
                    seen.add(source_key)
                    sources.append(
                        DocumentSource(
                            id=source_key,
                            name=child.name,
                            source_type=SourceType.article,
                            indexed=False,
                            path=str(child),
                        )
                    )
        return sources

    def _source_type(self, value: str | None) -> SourceType:
        if not value:
            return SourceType.unknown
        try:
            return SourceType(value)
        except ValueError:
            return SourceType.unknown

    def _source_key(self, source: str) -> str:
        return " ".join(source.strip().lower().split()) or "unknown"
