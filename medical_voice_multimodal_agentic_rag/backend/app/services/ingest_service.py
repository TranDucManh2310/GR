import hashlib
import html
import re
from pathlib import Path
from typing import Any

from app.schemas import IngestResponse, SourceType
from app.services.phi_filter_service import PhiFilterService
from app.services.retrieval_service import RetrievalService

try:
    import pypdf
    _PYPDF_AVAILABLE = True
except ImportError:
    _PYPDF_AVAILABLE = False


class IngestService:
    def __init__(self, retrieval_service: RetrievalService | None = None):
        self.retrieval_service = retrieval_service or RetrievalService()
        self.phi_filter = PhiFilterService()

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
        text, decode_warnings = self._decode_document(content, filename)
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
                    "Không tìm thấy văn bản có thể trích xuất. "
                    "Với PDF scan, cần cài thêm 'pypdf' và tesseract OCR.",
                ],
            )

        redacted_text = self.phi_filter.redact(text)
        if redacted_text != text:
            warnings.append("Đã ẩn thông tin định danh cá nhân tiềm năng trước khi lập chỉ mục.")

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

    def _decode_document(self, content: bytes, filename: str) -> tuple[str, list[str]]:
        extension = Path(filename).suffix.lower()
        warnings: list[str] = []

        if extension == ".pdf":
            text, pdf_warnings = self._extract_pdf(content)
            warnings.extend(pdf_warnings)
            if text.strip():
                return text, warnings
            # Fall through to text decode attempt if PDF extraction failed

        for encoding in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                decoded = content.decode(encoding)
            except UnicodeDecodeError:
                continue
            if extension in {".html", ".htm"}:
                text = self._strip_html(decoded)
            else:
                text = self._strip_binary_noise(decoded)
            if len(text.split()) >= 5:
                return text, warnings

        return "", warnings

    def _extract_pdf(self, content: bytes) -> tuple[str, list[str]]:
        warnings: list[str] = []
        if not _PYPDF_AVAILABLE:
            warnings.append(
                "pypdf chưa được cài đặt — không thể trích xuất PDF. "
                "Chạy: pip install pypdf"
            )
            return "", warnings

        import io
        try:
            reader = pypdf.PdfReader(io.BytesIO(content))
            pages: list[str] = []
            for page_number, page in enumerate(reader.pages, start=1):
                page_text = page.extract_text() or ""
                if page_text.strip():
                    pages.append(f"[PAGE {page_number}]\n{page_text.strip()}")
            text = "\n\n".join(pages)
            if not text.strip():
                warnings.append(
                    "PDF không chứa text nhúng (có thể là scan). "
                    "Cần OCR pipeline (Tesseract/Google Vision) để trích xuất."
                )
            return text, warnings
        except Exception as exc:
            warnings.append(f"Lỗi đọc PDF: {type(exc).__name__}: {exc}")
            return "", warnings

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
        if any(kw in name for kw in ("guideline", "phac-do", "protocol", "huong-dan", "hướng-dẫn")):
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
