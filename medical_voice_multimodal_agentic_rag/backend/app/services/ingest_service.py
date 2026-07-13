import hashlib
import html
import io
import re
from pathlib import Path
from typing import Any

from app.schemas import IngestResponse, SourceType
from app.services.document_ai_service import DocumentAIService
from app.services.phi_filter_service import PhiFilterService
from app.services.retrieval_service import RetrievalService

try:
    import pypdf

    _PYPDF_AVAILABLE = True
except ImportError:
    _PYPDF_AVAILABLE = False

try:
    import docx
    import openpyxl
    from pptx import Presentation

    _OFFICE_AVAILABLE = True
except ImportError:
    _OFFICE_AVAILABLE = False


class IngestService:
    def __init__(self, retrieval_service: RetrievalService | None = None):
        self.retrieval_service = retrieval_service or RetrievalService()
        self.phi_filter = PhiFilterService()
        self.document_ai = DocumentAIService()

    async def ingest(
        self,
        content: bytes,
        filename: str,
        metadata: dict[str, Any] | None = None,
        document_id: str | None = None,
        source_name: str | None = None,
    ) -> IngestResponse:
        digest = hashlib.sha256(content + filename.encode("utf-8")).hexdigest()[:16]
        document_id = document_id or f"doc-{digest}"
        source_name = source_name or filename
        metadata = {"filename": filename, "sha256_16": digest, **(metadata or {})}
        source_type = self._infer_source_type(filename)
        text, decode_warnings = await self._decode_document(content, filename)
        warnings = list(decode_warnings)

        if not text.strip():
            return IngestResponse(
                document_id=document_id,
                source_name=source_name,
                status="rejected_empty_text",
                chunks_indexed=0,
                source_type=source_type,
                warnings=[
                    *warnings,
                    "No extractable text was found. For scanned PDFs/images, enable DOCUMENT_AI_PROVIDER.",
                ],
            )

        redacted_text, phi_warnings = await self.phi_filter.redact_for_ingest(text)
        warnings.extend(phi_warnings)

        chunks_indexed = self.retrieval_service.add_document(
            document_id=document_id,
            source=source_name,
            source_type=source_type.value,
            content=redacted_text,
            metadata=metadata,
        )
        return IngestResponse(
            document_id=document_id,
            source_name=source_name,
            status="indexed",
            chunks_indexed=chunks_indexed,
            source_type=source_type,
            warnings=warnings,
        )

    async def _decode_document(self, content: bytes, filename: str) -> tuple[str, list[str]]:
        text, warnings = self._decode_document_local(content, filename)
        if text.strip() or not self.document_ai.enabled():
            return text, warnings

        ai_text, ai_warnings = await self.document_ai.extract_text(content, filename)
        warnings.extend(ai_warnings)
        return ai_text, warnings

    def _decode_document_local(self, content: bytes, filename: str) -> tuple[str, list[str]]:
        extension = Path(filename).suffix.lower()
        warnings: list[str] = []

        if extension == ".pdf":
            text, pdf_warnings = self._extract_pdf(content)
            warnings.extend(pdf_warnings)
            if text.strip():
                return text, warnings
            # Never decode a failed PDF as Latin-1: doing so turns PDF binary or
            # an HTML error page saved with a .pdf suffix into searchable noise.
            if content.lstrip().lower().startswith((b"<!doctype html", b"<html")):
                warnings.append("The .pdf URL returned HTML instead of a PDF document.")
            return "", warnings

        if extension in {".docx", ".xlsx", ".pptx"}:
            text, office_warnings = self._extract_office(content, extension)
            warnings.extend(office_warnings)
            return text, warnings

        for encoding in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                decoded = content.decode(encoding)
            except UnicodeDecodeError:
                continue
            if extension in {".html", ".htm", ".xml"}:
                text = self._strip_html(decoded)
            else:
                text = self._strip_binary_noise(decoded)
            if len(text.split()) >= 5:
                return text, warnings

        return "", warnings

    def _extract_pdf(self, content: bytes) -> tuple[str, list[str]]:
        warnings: list[str] = []
        if not _PYPDF_AVAILABLE:
            warnings.append("pypdf is not installed; local PDF text extraction is unavailable.")
            return "", warnings

        try:
            reader = pypdf.PdfReader(io.BytesIO(content))
            pages: list[str] = []
            for page_number, page in enumerate(reader.pages, start=1):
                page_text = page.extract_text() or ""
                if page_text.strip():
                    pages.append(f"[PAGE {page_number}]\n{page_text.strip()}")
            text = "\n\n".join(pages)
            if not text.strip():
                warnings.append("PDF has no embedded text; external Document AI/OCR may be needed.")
            return text, warnings
        except Exception as exc:
            warnings.append(f"PDF read failed: {type(exc).__name__}: {exc}")
            return "", warnings

    def _extract_office(self, content: bytes, extension: str) -> tuple[str, list[str]]:
        if not _OFFICE_AVAILABLE:
            return "", ["Office extraction dependencies are not installed."]
        try:
            if extension == ".docx":
                document = docx.Document(io.BytesIO(content))
                blocks = [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]
                for table in document.tables:
                    blocks.extend(
                        "\t".join(cell.text.strip() for cell in row.cells)
                        for row in table.rows
                        if any(cell.text.strip() for cell in row.cells)
                    )
                return "\n".join(blocks), []
            if extension == ".xlsx":
                workbook = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
                blocks: list[str] = []
                for sheet in workbook.worksheets:
                    blocks.append(f"[SHEET {sheet.title}]")
                    for row in sheet.iter_rows(values_only=True):
                        values = [str(value).strip() for value in row if value is not None and str(value).strip()]
                        if values:
                            blocks.append("\t".join(values))
                workbook.close()
                return "\n".join(blocks), []
            presentation = Presentation(io.BytesIO(content))
            blocks = []
            for slide_number, slide in enumerate(presentation.slides, start=1):
                blocks.append(f"[SLIDE {slide_number}]")
                for shape in slide.shapes:
                    if hasattr(shape, "text") and shape.text.strip():
                        blocks.append(shape.text.strip())
            return "\n".join(blocks), []
        except Exception as exc:
            return "", [f"Office document read failed: {type(exc).__name__}: {exc}"]

    def _strip_binary_noise(self, text: str) -> str:
        printable = "".join(ch if ch.isprintable() or ch in "\n\t" else " " for ch in text)
        printable = re.sub(r"[ \t]+", " ", printable)
        printable = re.sub(r"\n{3,}", "\n\n", printable)
        return "\n".join(line.strip() for line in printable.splitlines()).strip()

    def _strip_html(self, text: str) -> str:
        text = re.sub(r"(?is)<(script|style|noscript|svg|header|footer|nav)[^>]*>.*?</\1>", " ", text)
        text = re.sub(r"(?is)<br\s*/?>", "\n", text)
        text = re.sub(r"(?is)</(p|div|section|article|li|tr|h[1-6])>", "\n", text)
        text = re.sub(r"(?is)<[^>]+>", " ", text)
        text = html.unescape(text)
        return self._strip_binary_noise(text)

    def _infer_source_type(self, filename: str) -> SourceType:
        name = filename.lower()
        if any(kw in name for kw in ("guideline", "phac-do", "protocol", "huong-dan", "huong-dan")):
            return SourceType.guideline
        if any(kw in name for kw in ("radiology", "xray", "x-quang", "ct-scan", "mri")):
            return SourceType.radiology_report
        if any(kw in name for kw in ("patient", "education", "giao-duc", "benh-nhan")):
            return SourceType.patient_education
        if any(kw in name for kw in ("note", "transcript", "ho-so", "benh-an")):
            return SourceType.clinical_note
        if any(kw in name for kw in ("drug", "thuoc", "medication", "formulary")):
            return SourceType.local_policy
        return SourceType.unknown
