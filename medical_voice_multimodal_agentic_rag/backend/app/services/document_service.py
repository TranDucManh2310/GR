from pathlib import Path

from app.schemas import DocumentSource, SourceType
from app.services.retrieval_service import RetrievalService


class DocumentService:
    def __init__(self, retrieval_service: RetrievalService | None = None):
        self.retrieval_service = retrieval_service or RetrievalService()

    def list_sources(self) -> list[DocumentSource]:
        sources: list[DocumentSource] = []
        seen: set[str] = set()

        for document in self.retrieval_service.list_indexed_documents():
            source = document.get("source", "unknown")
            source_id = document.get("id", source)
            seen.add(source_id)
            sources.append(
                DocumentSource(
                    id=source_id,
                    name=source,
                    source_type=self._source_type(document.get("source_type")),
                    indexed=True,
                    path=source,
                )
            )

        raw_root = Path(__file__).resolve().parents[3] / "data" / "raw"
        if raw_root.exists():
            for child in raw_root.iterdir():
                if child.is_dir() and child.name != "_archives" and child.name not in seen:
                    sources.append(
                        DocumentSource(
                            id=child.name,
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
