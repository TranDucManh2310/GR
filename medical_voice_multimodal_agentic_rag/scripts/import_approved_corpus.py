"""Batch-import only included + approved documents into the retrieval index."""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import os
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=project_root)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--report", type=Path)
    return parser.parse_args()


async def run() -> int:
    args = parse_args()
    project_root = args.project_root.resolve()
    manifest = args.manifest or project_root / "data/processed/trusted_medical_curated/curation_manifest.csv"
    report = args.report or manifest.parent / "ingest_report.csv"

    # Respect real service configuration when present. Load it before applying
    # private/local defaults so configured API providers take precedence.
    backend_root = project_root / "backend"
    try:
        from dotenv import load_dotenv

        load_dotenv(backend_root / ".env", override=False)
    except ImportError:
        pass
    os.environ.setdefault("REQUIRE_API_SERVICES", "false")
    os.environ.setdefault("RETRIEVAL_BACKEND", "sparse_bm25")
    os.environ.setdefault("PHI_PROVIDER", "regex")
    os.environ.setdefault("DOCUMENT_AI_PROVIDER", "none")
    os.environ.setdefault("VISUAL_SEARCH_ENABLED", "false")
    os.environ.setdefault("NEURAL_RERANKING_ENABLED", "false")
    sys.path.insert(0, str(backend_root))
    # Settings uses env_file=".env"; run from backend so backend/.env service
    # keys/providers are picked up without copying secrets into this script.
    os.chdir(backend_root)

    from app.services.ingest_service import IngestService
    from app.services.medical_index_service import MedicalLexicalIndexService

    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        approved = [
            row
            for row in csv.DictReader(handle)
            if row.get("status") == "included" and row.get("review_status") == "approved"
        ]

    index_service = MedicalLexicalIndexService()
    ingest_service = IngestService()
    if index_service.index_path.exists():
        index = index_service.load_or_build()
    else:
        # A curated-corpus import must not silently mix in demo/seed datasets.
        index = index_service._empty_index()
        index_service._index = index
    existing = index.get("documents", {})
    records: list[dict] = []
    report_rows: list[dict] = []

    for position, row in enumerate(approved, start=1):
        path = Path(row["curated_path"])
        print(f"[{position}/{len(approved)}] {path.name}", flush=True)
        if not path.is_file():
            report_rows.append(_report_row("failed", path, error="Approved file is missing."))
            continue

        content = path.read_bytes()
        digest = hashlib.sha256(content + path.name.encode("utf-8")).hexdigest()[:16]
        document_id = f"doc-{digest}"
        if document_id in existing:
            document = index_service.get_document(document_id) or {}
            report_rows.append(
                _report_row(
                    "already_indexed",
                    path,
                    document_id=document_id,
                    source_name=document.get("source", ""),
                    chunks_indexed=document.get("child_count", 0),
                    source_type=document.get("source_type", ""),
                )
            )
            continue

        text, warnings = await ingest_service._decode_document(content, path.name)
        del content
        if not text.strip():
            report_rows.append(
                _report_row(
                    "rejected_empty_text",
                    path,
                    document_id=document_id,
                    error=" | ".join(warnings or ["No extractable text; OCR/Document AI is required."]),
                )
            )
            continue

        redacted_text, phi_warnings = await ingest_service.phi_filter.redact_for_ingest(text)
        source_name = f"{row['source_id']}: {path.name}"
        source_type = ingest_service._infer_source_type(path.name).value
        metadata = {
            "filename": path.name,
            "sha256_16": digest,
            "source_id": row.get("source_id", ""),
            "source_url": row.get("source_url", ""),
            "source_tier": row.get("tier", ""),
            "jurisdiction": row.get("jurisdiction", ""),
            "languages": row.get("languages", ""),
            "topics": row.get("topics", ""),
            "category": row.get("category", ""),
            "publication_date": row.get("publication_date", ""),
            "effective_date": row.get("effective_date", ""),
            "superseded_status": row.get("superseded_status", ""),
            "review_status": row.get("review_status", ""),
            "content_sha256": row.get("sha256", ""),
        }
        records.append(
            {
                "document_id": document_id,
                "source": source_name,
                "source_type": source_type,
                "content": redacted_text,
                "metadata": metadata,
            }
        )
        report_rows.append(
            _report_row(
                "prepared",
                path,
                document_id=document_id,
                source_name=source_name,
                source_type=source_type,
                error=" | ".join([*warnings, *phi_warnings]),
            )
        )

    print(f"Building one batch index for {len(records)} new documents...", flush=True)
    chunk_counts = index_service.upsert_documents(records)
    if not records and index_service.settings.retrieval_backend == "qdrant_hybrid":
        print("No new documents; synchronizing the existing approved corpus to Qdrant...", flush=True)
        index_service.rebuild_derived_indexes()
    for row in report_rows:
        if row["status"] == "prepared":
            row["status"] = "indexed"
            row["chunks_indexed"] = chunk_counts.get(row["document_id"], 0)

    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report_rows[0].keys()))
        writer.writeheader()
        writer.writerows(report_rows)

    index_stats = index_service.stats()
    qdrant_ready = (
        index_service.settings.retrieval_backend != "qdrant_hybrid"
        or index_stats.get("qdrant_status") == "ready"
    )
    summary = {
        "approved": len(approved),
        "indexed_now": sum(row["status"] == "indexed" for row in report_rows),
        "already_indexed": sum(row["status"] == "already_indexed" for row in report_rows),
        "rejected_empty_text": sum(row["status"] == "rejected_empty_text" for row in report_rows),
        "failed": sum(row["status"] == "failed" for row in report_rows),
        "chunks": sum(int(row["chunks_indexed"]) for row in report_rows),
        "report": str(report),
        "qdrant_ready": qdrant_ready,
        "index_stats": index_stats,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0 if not summary["failed"] and qdrant_ready else 1


def _report_row(
    status: str,
    path: Path,
    *,
    document_id: str = "",
    source_name: str = "",
    chunks_indexed: int = 0,
    source_type: str = "",
    error: str = "",
) -> dict:
    return {
        "status": status,
        "file": str(path),
        "document_id": document_id,
        "source_name": source_name,
        "chunks_indexed": chunks_indexed,
        "source_type": source_type,
        "error": error,
    }


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run()))
