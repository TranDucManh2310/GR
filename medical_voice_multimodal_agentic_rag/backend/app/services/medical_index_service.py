import hashlib
import json
import math
import os
import re
import tempfile
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from threading import RLock
from typing import Any

from app.config import get_settings
from app.services.qdrant_hybrid_service import QdrantHybridService
from app.services.vietnamese import tokenize as vi_tokenize

try:
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover - optional production dependency path
    faiss = None
    np = None
    SentenceTransformer = None


STOPWORDS = {
    "about",
    "after",
    "and",
    "are",
    "ban",
    "can",
    "cho",
    "co",
    "does",
    "for",
    "from",
    "gi",
    "hay",
    "how",
    "into",
    "nhu",
    "not",
    "nen",
    "the",
    "this",
    "toi",
    "trong",
    "what",
    "when",
    "with",
    "your",
}

PAGE_MARKER_RE = re.compile(r"^\[PAGE\s+(\d+)\]$", re.IGNORECASE)

MEDICAL_SECTION_ALIASES = {
    "abstract": ("abstract", "summary", "tom tat"),
    "chief_complaint": ("chief complaint", "presenting complaint", "ly do vao vien"),
    "history": ("history", "medical history", "past medical history", "hpi", "tien su", "benh su"),
    "symptoms": ("symptoms", "clinical signs", "signs and symptoms", "trieu chung", "dau hieu"),
    "assessment": ("assessment", "impression", "nhan dinh", "danh gia"),
    "diagnosis": ("diagnosis", "differential diagnosis", "chan doan", "chan doan phan biet"),
    "indications": ("indications", "uses", "chi dinh"),
    "contraindications": ("contraindications", "do not use", "chong chi dinh"),
    "dosage": ("dosage", "dose", "dosing", "administration", "posology", "lieu dung", "cach dung"),
    "warnings": ("warnings", "precautions", "boxed warning", "canh bao", "than trong"),
    "adverse_reactions": ("adverse reactions", "side effects", "tac dung phu", "phan ung co hai"),
    "drug_interactions": ("drug interactions", "interactions", "tuong tac thuoc"),
    "labs": ("laboratory", "lab tests", "xet nghiem", "can lam sang"),
    "imaging": ("imaging", "radiology", "ct", "mri", "xray", "x-quang", "chan doan hinh anh"),
    "treatment": ("treatment", "management", "therapy", "dieu tri", "xu tri"),
    "emergency": ("emergency", "urgent", "red flags", "cap cuu", "dau hieu nguy hiem"),
    "follow_up": ("follow-up", "monitoring", "theo doi", "tai kham"),
    "patient_education": ("patient education", "counseling", "giao duc benh nhan", "tu van"),
    "plan": ("plan", "care plan", "ke hoach"),
}

DRUG_SAFETY_SECTION_TYPES = {
    "contraindications",
    "dosage",
    "warnings",
    "adverse_reactions",
    "drug_interactions",
}

TABLE_OR_LIST_RE = re.compile(r"^\s*(?:[-*+•]|[0-9]+[.)]|[A-Za-z]\)|\|)")
DOSAGE_RE = re.compile(
    r"\b(?:\d+(?:[.,]\d+)?\s*(?:mg|mcg|g|kg|ml|l|iu|units?|tablet|tab|capsule|cap|"
    r"microgram|milligram|gram|mmol|mEq|%)|q\d+h|bid|tid|qid|prn|iv|im|sc|po)\b",
    re.IGNORECASE,
)
LAB_VALUE_RE = re.compile(r"\b(?:hb|hba1c|wbc|rbc|platelet|creatinine|egfr|alt|ast|crp|glucose)\b", re.IGNORECASE)


class MedicalLexicalIndexService:
    """Small local parent-child retrieval index.

    This is intentionally dependency-light so the project has a working RAG
    engine before FAISS/Qdrant and embedding models are introduced.
    """

    INDEX_VERSION = 3

    def __init__(
        self,
        project_root: Path | None = None,
        index_path: Path | None = None,
        max_pubmedqa: int = 300,
        max_vietmed_segments: int = 180,
    ):
        self.settings = get_settings()
        self.project_root = project_root or Path(__file__).resolve().parents[3]
        self.index_path = index_path or self.project_root / "storage" / "indexes" / "medical_lexical_index.json"
        self.vector_store_path = self.project_root / self.settings.vector_store_path
        self.faiss_index_path = self.vector_store_path / "medical_child_dense.faiss"
        self.faiss_metadata_path = self.vector_store_path / "medical_child_dense_metadata.json"
        self.raw_root = self.project_root / "data" / "raw"
        self.max_pubmedqa = max_pubmedqa
        self.max_vietmed_segments = max_vietmed_segments
        self._index: dict[str, Any] | None = None
        self._index_lock = RLock()
        self._dense_model = None
        self._qdrant_service = QdrantHybridService(project_root=self.project_root)

    def search(self, query: str, source_filter: str | None = None, limit: int = 5) -> list[dict[str, Any]]:
        index = self.load_or_build()
        query_tokens = self._tokens(query)
        if not query_tokens:
            return []

        if self.settings.retrieval_backend == "qdrant_hybrid":
            return self._qdrant_search(index, query, source_filter, limit)

        sparse_results = self._sparse_search(index, query_tokens, source_filter, limit=max(limit * 3, 12))
        dense_results = self._dense_search(index, query, source_filter, limit=max(limit * 3, 12))
        if dense_results:
            return self._merge_hybrid_results(sparse_results, dense_results)[:limit]
        return sparse_results[:limit]

    def _sparse_search(
        self,
        index: dict[str, Any],
        query_tokens: list[str],
        source_filter: str | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        child_chunks = index["child_chunks"]
        parents = index["parent_chunks"]
        document_count = max(len(child_chunks), 1)
        avg_len = index["stats"].get("avg_child_token_count") or 1.0

        scored: list[dict[str, Any]] = []
        for child in child_chunks:
            parent = parents.get(child["parent_id"])
            if not parent:
                continue
            if source_filter and source_filter.lower() not in parent["source"].lower():
                continue

            child_tokens = child.get("tokens") or []
            if not child_tokens:
                continue
            token_counts = Counter(child_tokens)
            score = 0.0
            matched_terms: list[str] = []
            for token in query_tokens:
                frequency = token_counts.get(token, 0)
                if frequency == 0:
                    continue
                matched_terms.append(token)
                df = index["document_frequency"].get(token, 0)
                idf = math.log(1 + (document_count - df + 0.5) / (df + 0.5))
                denominator = frequency + 1.2 * (1 - 0.75 + 0.75 * len(child_tokens) / avg_len)
                score += idf * ((frequency * 2.2) / denominator)

            if score <= 0:
                continue

            scored.append(self._context_from_child(parent, child, score, matched_terms))

        scored.sort(key=lambda item: item["score"], reverse=True)
        for rank, item in enumerate(scored, start=1):
            item["sparse_rank"] = rank
            item["sparse_score"] = item["score"]
            item["retrieval_backend"] = "sparse_bm25"
        return self._dedupe_by_parent(scored)[:limit]

    def _dense_search(
        self,
        index: dict[str, Any],
        query: str,
        source_filter: str | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        if self.settings.retrieval_backend not in {"hybrid_faiss", "faiss"}:
            return []
        if faiss is None or np is None or SentenceTransformer is None:
            index["stats"]["vector_status"] = "disabled_missing_faiss_or_sentence_transformers"
            return []
        if not self._ensure_dense_index(index):
            return []

        try:
            dense_index = faiss.read_index(str(self.faiss_index_path))
            metadata = json.loads(self.faiss_metadata_path.read_text(encoding="utf-8"))
            query_vector = self._encode_texts([query])
            distances, indices = dense_index.search(query_vector, min(limit * 2, dense_index.ntotal))
        except Exception as exc:
            index["stats"]["vector_status"] = f"dense_search_failed:{type(exc).__name__}"
            return []

        parents = index["parent_chunks"]
        children_by_id = index["child_chunks_by_id"]
        results: list[dict[str, Any]] = []
        for rank, (distance, child_index) in enumerate(zip(distances[0], indices[0]), start=1):
            if child_index < 0:
                continue
            child_id = metadata["child_ids"][int(child_index)]
            child = children_by_id.get(child_id)
            if not child:
                continue
            parent = parents.get(child["parent_id"])
            if not parent:
                continue
            if source_filter and source_filter.lower() not in parent["source"].lower():
                continue
            context = self._context_from_child(parent, child, float(distance), [])
            context["dense_rank"] = rank
            context["dense_score"] = float(distance)
            context["retrieval_backend"] = "dense_faiss"
            results.append(context)
            if len(results) >= limit:
                break
        return self._dedupe_by_parent(results)

    def retrieve(self, section_id: str) -> dict[str, Any] | None:
        index = self.load_or_build()
        parents = index["parent_chunks"]
        child = index["child_chunks_by_id"].get(section_id)
        if child:
            parent = parents.get(child["parent_id"])
            return self._context_from_child(parent, child, child.get("score", 0.5), []) if parent else None

        parent = parents.get(section_id)
        if not parent:
            return None
        snippet = parent["content"][:420]
        return {
            "id": parent["id"],
            "parent_id": parent["id"],
            "child_id": None,
            "source": parent["source"],
            "source_type": parent["source_type"],
            "section": parent["section"],
            "page": parent.get("page"),
            "snippet": snippet,
            "content": parent["content"],
            "citation": self._citation(parent, snippet),
            "score": 0.5,
            "matched_terms": [],
            "section_type": parent.get("metadata", {}).get("section_type"),
            "clinical_tags": parent.get("metadata", {}).get("clinical_tags", []),
            "has_table": parent.get("metadata", {}).get("has_table", False),
            "has_dosage": parent.get("metadata", {}).get("has_dosage", False),
            "chunk_role": parent.get("metadata", {}).get("chunk_role"),
        }

    def upsert_document(
        self,
        document_id: str,
        source: str,
        source_type: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        index = self.load_or_build()
        metadata = metadata or {}
        self._remove_document(index, document_id)
        parent_chunks = self._make_parent_chunks(
            document_id=document_id,
            source=source,
            source_type=source_type,
            text=content,
            section_prefix=metadata.get("section_prefix") or source,
            metadata=metadata,
        )
        for parent in parent_chunks:
            index["parent_chunks"][parent["id"]] = parent
            index["documents"][document_id] = {
                "id": document_id,
                "source": source,
                "source_type": source_type,
                "parent_count": len(parent_chunks),
                "metadata": metadata,
            }
        self._refresh_child_index(index)
        self._save(index)
        self._index = index
        return len([child for child in index["child_chunks"] if child["document_id"] == document_id])

    def upsert_documents(self, documents: list[dict[str, Any]]) -> dict[str, int]:
        """Upsert a corpus and rebuild the derived child index only once.

        This is intended for trusted offline corpus imports. The regular API keeps
        using ``upsert_document`` so an interactive upload remains durable as soon
        as its request completes.
        """
        if not documents:
            return {}

        index = self.load_or_build()
        document_ids: list[str] = []
        for document in documents:
            document_id = str(document["document_id"])
            source = str(document["source"])
            source_type = str(document["source_type"])
            content = str(document["content"])
            metadata = dict(document.get("metadata") or {})
            document_ids.append(document_id)
            self._remove_document(index, document_id)
            parent_chunks = self._make_parent_chunks(
                document_id=document_id,
                source=source,
                source_type=source_type,
                text=content,
                section_prefix=metadata.get("section_prefix") or source,
                metadata=metadata,
            )
            for parent in parent_chunks:
                index["parent_chunks"][parent["id"]] = parent
            if parent_chunks:
                index["documents"][document_id] = {
                    "id": document_id,
                    "source": source,
                    "source_type": source_type,
                    "parent_count": len(parent_chunks),
                    "metadata": metadata,
                }

        self._refresh_child_index(index)
        self._save(index)
        self._index = index
        counts = {document_id: 0 for document_id in document_ids}
        for child in index["child_chunks"]:
            document_id = child["document_id"]
            if document_id in counts:
                counts[document_id] += 1
        return counts

    def rebuild_derived_indexes(self) -> dict[str, Any]:
        """Rebuild child/vector indexes from the durable parent-document store.

        This is used when an existing local corpus is promoted to a managed
        retrieval backend such as Qdrant without re-importing every source file.
        """
        index = self.load_or_build()
        self._refresh_child_index(index)
        self._save(index)
        self._index = index
        return dict(index.get("stats") or {})

    def list_documents(self) -> list[dict[str, Any]]:
        # In managed Qdrant mode the container has no persisted local index
        # (ephemeral filesystem), so source the document list from Qdrant.
        if self.settings.retrieval_backend.lower().strip() == "qdrant_hybrid":
            return self._qdrant_service.list_documents()
        return list(self.load_or_build()["documents"].values())

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        index = self.load_or_build()
        document = index["documents"].get(document_id)
        if not document:
            return None
        child_count = sum(1 for child in index["child_chunks"] if child["document_id"] == document_id)
        return {
            **document,
            "child_count": child_count,
        }

    def list_document_chunks(self, document_id: str, include_content: bool = False) -> list[dict[str, Any]]:
        index = self.load_or_build()
        chunks: list[dict[str, Any]] = []
        for child in index["child_chunks"]:
            if child["document_id"] != document_id:
                continue
            item = {
                "id": child["id"],
                "parent_id": child["parent_id"],
                "document_id": child["document_id"],
                "source": child["source"],
                "source_type": child["source_type"],
                "section": child.get("section"),
                "page": child.get("page"),
                "section_type": child.get("section_type"),
                "clinical_tags": child.get("clinical_tags", []),
                "has_table": child.get("has_table", False),
                "has_dosage": child.get("has_dosage", False),
                "chunk_role": child.get("chunk_role"),
                "snippet": child.get("snippet"),
            }
            if include_content:
                item["content"] = child.get("content")
            chunks.append(item)
        return chunks

    def delete_document(self, document_id: str) -> bool:
        index = self.load_or_build()
        if document_id not in index["documents"]:
            return False
        self._remove_document(index, document_id)
        self._refresh_child_index(index)
        self._save(index)
        self._index = index
        return True

    def delete_documents_by_session(self, conversation_id: str) -> int:
        index = self.load_or_build()
        document_ids = [
            document_id
            for document_id, document in index["documents"].items()
            if document.get("metadata", {}).get("temporary_session_document")
            and document.get("metadata", {}).get("session_id") == conversation_id
        ]
        if not document_ids:
            return 0

        for document_id in document_ids:
            self._remove_document(index, document_id)
        self._refresh_child_index(index)
        self._save(index)
        self._index = index
        return len(document_ids)

    def stats(self) -> dict[str, Any]:
        stats = dict(self.load_or_build()["stats"])
        if self.settings.require_api_services:
            validation_error = self._qdrant_service._validate_api_service_config()
            if validation_error:
                stats["qdrant_status"] = validation_error
                stats["qdrant_mode"] = "qdrant_cloud_required"
                stats["embedding_provider"] = self.settings.embedding_provider
        return stats

    def rebuild(self) -> dict[str, Any]:
        with self._index_lock:
            index = self._empty_index()
            for document in self._seed_documents():
                for parent in self._make_parent_chunks(**document):
                    index["parent_chunks"][parent["id"]] = parent
                index["documents"][document["document_id"]] = {
                    "id": document["document_id"],
                    "source": document["source"],
                    "source_type": document["source_type"],
                    "parent_count": len(
                        [
                            parent
                            for parent in index["parent_chunks"].values()
                            if parent["document_id"] == document["document_id"]
                        ]
                    ),
                    "metadata": document.get("metadata", {}),
                }
            self._refresh_child_index(index)
            self._save(index)
            self._index = index
            return index["stats"]

    def load_or_build(self) -> dict[str, Any]:
        with self._index_lock:
            if self._index is not None:
                return self._index
            if self.index_path.exists():
                with self.index_path.open("r", encoding="utf-8") as handle:
                    loaded = json.load(handle)
                required_keys = {
                    "documents",
                    "parent_chunks",
                    "child_chunks",
                    "child_chunks_by_id",
                    "document_frequency",
                    "stats",
                }
                if (
                    loaded.get("version") == self.INDEX_VERSION
                    and required_keys.issubset(loaded.keys())
                    and isinstance(loaded.get("stats"), dict)
                ):
                    self._index = loaded
                    return loaded
            self.rebuild()
            if self._index is None:
                self._index = self._empty_index()
            return self._index

    def _seed_documents(self) -> list[dict[str, Any]]:
        documents: list[dict[str, Any]] = []
        documents.extend(self._pubmedqa_documents())
        documents.extend(self._vietmed_documents())
        documents.extend(self._clds_guideline_documents())
        documents.extend(self._clds_pubmed_documents())
        documents.extend(self._clds_drug_documents())
        return documents

    def _clds_guideline_documents(self) -> list[dict[str, Any]]:
        path = self.raw_root / "clds" / "guidelines" / "vn_clinical_guidelines.json"
        if not path.exists():
            return []
        try:
            guidelines = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []

        documents: list[dict[str, Any]] = []
        for guideline in guidelines:
            g_id = guideline.get("id", "")
            title = guideline.get("title", "")
            source = guideline.get("source", "VN Clinical Guidelines")
            source_type = guideline.get("source_type", "guideline")
            year = guideline.get("year", "")
            for i, section in enumerate(guideline.get("sections", [])):
                section_title = section.get("title", f"Section {i + 1}")
                content = section.get("content", "")
                if not content:
                    continue
                documents.append(
                    {
                        "document_id": f"{g_id}-sec-{i}",
                        "source": source,
                        "source_type": source_type,
                        "text": f"{title}. {section_title}. {content}",
                        "section_prefix": f"{title} — {section_title}",
                        "metadata": {"dataset": "vn_clds_guideline", "guideline_id": g_id, "year": year},
                    }
                )
        return documents

    def _clds_pubmed_documents(self) -> list[dict[str, Any]]:
        pubmed_dir = self.raw_root / "clds" / "pubmed"
        if not pubmed_dir.exists():
            return []

        documents: list[dict[str, Any]] = []
        seen_pmids: set[str] = set()
        for json_file in sorted(pubmed_dir.glob("*.json")):
            topic_slug = json_file.stem
            try:
                articles = json.loads(json_file.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            for article in articles:
                pmid = str(article.get("pmid", "")).strip()
                abstract = str(article.get("abstract", "")).strip()
                if not pmid or not abstract or pmid in seen_pmids:
                    continue
                seen_pmids.add(pmid)
                title = str(article.get("title", "")).strip()
                journal = str(article.get("journal", "")).strip()
                year = str(article.get("year", "")).strip()
                mesh = "; ".join(article.get("mesh", [])[:8])
                text = "\n\n".join(part for part in [title, abstract, f"MeSH: {mesh}" if mesh else ""] if part)
                documents.append(
                    {
                        "document_id": f"clds-pubmed-{pmid}",
                        "source": f"PubMed/{topic_slug}",
                        "source_type": "article",
                        "text": text,
                        "section_prefix": f"PMID {pmid}: {title[:80]} ({journal} {year})".strip(),
                        "metadata": {"dataset": "clds_pubmed", "pmid": pmid, "topic": topic_slug},
                    }
                )
        return documents

    def _clds_drug_documents(self) -> list[dict[str, Any]]:
        path = self.raw_root / "clds" / "drugs" / "openfda_labels.json"
        if not path.exists():
            return []
        try:
            drugs = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []

        documents: list[dict[str, Any]] = []
        for drug in drugs:
            drug_name = str(drug.get("drug_name", "")).strip()
            if not drug_name:
                continue
            brands = ", ".join(drug.get("brand_names", [])[:2])
            parts = [
                f"Drug: {drug_name}" + (f" ({brands})" if brands else ""),
                f"Indications: {drug.get('indications', '')}" if drug.get("indications") else "",
                f"Contraindications: {drug.get('contraindications', '')}" if drug.get("contraindications") else "",
                f"Warnings: {drug.get('warnings', '')}" if drug.get("warnings") else "",
                f"Dosage: {drug.get('dosage', '')}" if drug.get("dosage") else "",
                f"Drug Interactions: {drug.get('interactions', '')}" if drug.get("interactions") else "",
                f"Adverse Reactions: {drug.get('adverse_reactions', '')}" if drug.get("adverse_reactions") else "",
            ]
            text = "\n\n".join(p for p in parts if p)
            slug = re.sub(r"[^a-z0-9]+", "-", drug_name.lower()).strip("-")
            documents.append(
                {
                    "document_id": f"clds-drug-{slug}",
                    "source": "OpenFDA Drug Labels",
                    "source_type": "local_policy",
                    "text": text,
                    "section_prefix": f"Drug Safety: {drug_name}" + (f" / {brands}" if brands else ""),
                    "metadata": {"dataset": "clds_openfda", "drug": drug_name},
                }
            )
        return documents

    def _pubmedqa_documents(self) -> list[dict[str, Any]]:
        path = self.raw_root / "pubmedqa" / "data" / "ori_pqal.json"
        if not path.exists():
            return []
        with path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)

        documents: list[dict[str, Any]] = []
        for index, (pmid, item) in enumerate(raw.items()):
            if index >= self.max_pubmedqa:
                break
            question = str(item.get("QUESTION", "")).strip()
            contexts = " ".join(str(part).strip() for part in item.get("CONTEXTS", []) if str(part).strip())
            long_answer = str(item.get("LONG_ANSWER", "")).strip()
            decision = str(item.get("final_decision", "")).strip()
            text = "\n\n".join(part for part in [question, contexts, long_answer, decision] if part)
            if not text:
                continue
            documents.append(
                {
                    "document_id": f"pubmedqa-{pmid}",
                    "source": "PubMedQA",
                    "source_type": "article",
                    "text": text,
                    "section_prefix": f"PMID {pmid}: {question[:90]}",
                    "metadata": {"pmid": pmid, "dataset": "pubmedqa"},
                }
            )
        return documents

    def _vietmed_documents(self) -> list[dict[str, Any]]:
        paths = [
            self.raw_root / "multimed" / "VietMed" / "data_dump" / "vietmed_corpus_dev_v1.xml",
            self.raw_root / "multimed" / "VietMed" / "data_dump" / "vietmed_corpus_test_v1.xml",
        ]
        documents: list[dict[str, Any]] = []
        for path in paths:
            if not path.exists():
                continue
            try:
                tree = ET.parse(path)
            except ET.ParseError:
                continue
            for segment in tree.findall(".//segment"):
                if len(documents) >= self.max_vietmed_segments:
                    return documents
                text_node = segment.find("orth")
                text = (text_node.text or "").strip() if text_node is not None else ""
                if not text:
                    continue
                segment_name = segment.get("name", str(len(documents)))
                documents.append(
                    {
                        "document_id": f"vietmed-{segment_name}",
                        "source": "VietMed",
                        "source_type": "clinical_note",
                        "text": text,
                        "section_prefix": f"ASR segment {segment_name}",
                        "metadata": {
                            "dataset": "vietmed",
                            "segment": segment_name,
                            "start": segment.get("start"),
                            "end": segment.get("end"),
                        },
                    }
                )
        return documents

    def _make_parent_chunks(
        self,
        document_id: str,
        source: str,
        source_type: str,
        text: str,
        section_prefix: str,
        metadata: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        metadata = metadata or {}
        parent_blocks = self._split_parent_sections(text, source_type=source_type)
        parents: list[dict[str, Any]] = []
        for index, parent_block in enumerate(parent_blocks):
            parent_text = parent_block["content"]
            section_title = parent_block.get("section_title")
            section_label = section_prefix
            if section_title:
                section_label = f"{section_prefix} / {section_title}"
            if parent_block.get("part_count", 1) > 1:
                section_label = f"{section_label} / part {parent_block['part_index'] + 1}"
            parent_id = self._stable_id(f"{document_id}:parent:{index}:{parent_text[:80]}")
            parent_metadata = {
                **metadata,
                "chunking_strategy": "medical_structure_parent_child",
                "section_type": parent_block.get("section_type", "general"),
                "clinical_tags": parent_block.get("clinical_tags", []),
                "has_table": parent_block.get("has_table", False),
                "has_dosage": parent_block.get("has_dosage", False),
                "chunk_role": parent_block.get("chunk_role", "clinical_context"),
            }
            parents.append(
                {
                    "id": parent_id,
                    "document_id": document_id,
                    "source": source,
                    "source_type": source_type,
                    "section": section_label,
                    "page": parent_block.get("page") or metadata.get("page"),
                    "content": parent_text,
                    "metadata": parent_metadata,
                }
            )
        return parents

    def _split_parent_sections(self, text: str, source_type: str = "unknown") -> list[dict[str, Any]]:
        cleaned = self._normalize_text_for_chunking(text)
        if not cleaned:
            return []
        sections = self._split_medical_sections(cleaned)
        # Merge short adjacent sections so each parent carries a substantive idea
        # instead of a single bullet. Children can never exceed their parent, so this
        # is what actually raises context quality for bullet-heavy guideline corpora.
        target_parent = self._chunk_profile(source_type, "general")["parent_size"]
        sections = self._merge_small_sections(sections, target_words=int(target_parent * 0.8))
        parent_blocks: list[dict[str, Any]] = []
        for section in sections:
            profile = self._chunk_profile(source_type, section["section_type"])
            windows = self._pack_semantic_windows(
                section["content"],
                max_words=profile["parent_size"],
                overlap_words=profile["parent_overlap"],
            )
            part_count = len(windows)
            for part_index, window in enumerate(windows):
                clinical_tags = self._clinical_tags(window, section["section_type"])
                has_dosage = self._has_dosage(window)
                has_table = self._has_table_or_list(window)
                chunk_role = "drug_safety" if section["section_type"] in DRUG_SAFETY_SECTION_TYPES or has_dosage else "clinical_context"
                parent_blocks.append(
                    {
                        "content": window,
                        "section_title": section.get("section_title"),
                        "section_type": section["section_type"],
                        "page": section.get("page"),
                        "clinical_tags": clinical_tags,
                        "has_table": has_table,
                        "has_dosage": has_dosage,
                        "chunk_role": chunk_role,
                        "part_index": part_index,
                        "part_count": part_count,
                    }
                )
        return parent_blocks

    def _merge_small_sections(self, sections: list[dict[str, Any]], target_words: int) -> list[dict[str, Any]]:
        """Combine consecutive short sections up to ~target_words so parents are not
        single-bullet fragments. Section tags are recomputed downstream from the merged
        content, so only content/title/type/page need to be carried forward."""
        if not sections:
            return sections
        merged: list[dict[str, Any]] = []
        buf: dict[str, Any] | None = None
        buf_wc = 0
        for section in sections:
            wc = len(str(section.get("content", "")).split())
            if buf is None:
                buf, buf_wc = dict(section), wc
                continue
            if buf_wc + wc <= target_words:
                title = section.get("section_title")
                addition = (f"{title}\n" if title else "") + str(section.get("content", ""))
                buf["content"] = f"{buf['content']}\n{addition}".strip()
                buf_wc += wc
                # Keep the most specific section type/title when merging into a general buffer.
                if buf.get("section_type", "general") == "general" and section.get("section_type", "general") != "general":
                    buf["section_type"] = section["section_type"]
                    if not buf.get("section_title"):
                        buf["section_title"] = section.get("section_title")
            else:
                merged.append(buf)
                buf, buf_wc = dict(section), wc
        if buf is not None:
            merged.append(buf)
        return merged

    def _make_child_chunks(self, parent: dict[str, Any]) -> list[dict[str, Any]]:
        chunks: list[dict[str, Any]] = []
        section_type = parent.get("metadata", {}).get("section_type", "general")
        profile = self._chunk_profile(parent.get("source_type", "unknown"), section_type)
        child_texts = self._pack_semantic_windows(
            parent["content"],
            max_words=profile["child_size"],
            overlap_words=profile["child_overlap"],
        )
        for index, content in enumerate(child_texts):
            child_id = self._stable_id(f"{parent['id']}:child:{index}:{content[:80]}")
            clinical_tags = self._clinical_tags(content, section_type)
            has_dosage = self._has_dosage(content) or parent.get("metadata", {}).get("has_dosage", False)
            has_table = self._has_table_or_list(content) or parent.get("metadata", {}).get("has_table", False)
            chunks.append(
                {
                    "id": child_id,
                    "parent_id": parent["id"],
                    "document_id": parent["document_id"],
                    "source": parent["source"],
                    "source_type": parent["source_type"],
                    "section": parent["section"],
                    "page": parent.get("page"),
                    "section_type": section_type,
                    "clinical_tags": sorted(set([*parent.get("metadata", {}).get("clinical_tags", []), *clinical_tags])),
                    "has_table": has_table,
                    "has_dosage": has_dosage,
                    "chunk_role": "drug_safety_child" if section_type in DRUG_SAFETY_SECTION_TYPES or has_dosage else "clinical_context_child",
                    "snippet": content[:420],
                    "content": content,
                    "tokens": self._tokens(content),
                }
            )
        return chunks

    def _split_medical_sections(self, text: str) -> list[dict[str, Any]]:
        lines = [line.rstrip() for line in text.splitlines()]
        sections: list[dict[str, Any]] = []
        current_lines: list[str] = []
        current_title: str | None = None
        current_type = "general"
        current_page: int | None = None

        def flush() -> None:
            nonlocal current_lines
            content = "\n".join(line for line in current_lines if line.strip()).strip()
            if content:
                sections.append(
                    {
                        "section_title": current_title,
                        "section_type": current_type,
                        "page": current_page,
                        "content": content,
                    }
                )
            current_lines = []

        for raw_line in lines:
            line = raw_line.strip()
            if not line:
                if current_lines and current_lines[-1] != "":
                    current_lines.append("")
                continue

            page_match = PAGE_MARKER_RE.match(line)
            if page_match:
                flush()
                current_page = int(page_match.group(1))
                current_title = None
                current_type = "general"
                continue

            inline_heading = self._split_inline_heading(line)
            if inline_heading:
                heading, remainder = inline_heading
                if current_lines:
                    flush()
                current_title = heading
                current_type = self._section_type(heading)
                if remainder:
                    current_lines.append(remainder)
                continue

            if self._looks_like_heading(line):
                if current_lines:
                    flush()
                current_title = line.rstrip(":")
                current_type = self._section_type(current_title)
                continue

            current_lines.append(line)

        flush()
        if sections:
            return sections
        return [{"section_title": None, "section_type": "general", "page": None, "content": text}]

    def _looks_like_heading(self, line: str) -> bool:
        compact = line.strip()
        words = compact.split()
        if not compact or len(words) > 14:
            return False
        lower = self._fold_text(compact).rstrip(":")
        if compact.endswith(":"):
            return True
        if re.match(r"^(\d+(\.\d+)*[.)]?|[ivxlcdm]+[.)]?)\s+", lower):
            return True
        return self._section_type(lower) != "general" or compact.isupper()

    def _pack_semantic_windows(self, text: str, max_words: int, overlap_words: int) -> list[str]:
        units = self._split_semantic_units(text)
        chunks: list[str] = []
        current_units: list[str] = []
        current_word_count = 0

        for unit in units:
            unit_words = unit.split()
            if not unit_words:
                continue
            if len(unit_words) > max_words:
                if current_units:
                    chunks.append(self._join_units(current_units))
                    current_units = self._tail_units_for_overlap(current_units, overlap_words)
                    current_word_count = self._unit_word_count(current_units)
                chunks.extend(self._word_windows(unit_words, max_words, overlap_words))
                current_units = []
                current_word_count = 0
                continue
            if current_units and current_word_count + len(unit_words) > max_words:
                chunks.append(self._join_units(current_units))
                current_units = self._tail_units_for_overlap(current_units, overlap_words)
                current_word_count = self._unit_word_count(current_units)
            current_units.append(unit)
            current_word_count += len(unit_words)

        if current_units:
            chunks.append(self._join_units(current_units))

        # Avoid emitting a fragmentary tail: merge a too-small final window into the
        # previous one so retrieved context stays substantive.
        min_words = max(8, max_words // 3)
        if len(chunks) >= 2 and len(chunks[-1].split()) < min_words:
            tail = chunks.pop()
            chunks[-1] = self._join_units([chunks[-1], tail])
        return chunks

    def _split_semantic_units(self, text: str) -> list[str]:
        normalized = self._normalize_text_for_chunking(text)
        if not normalized:
            return []
        units: list[str] = []
        prose_buffer: list[str] = []

        def flush_prose() -> None:
            nonlocal prose_buffer
            if not prose_buffer:
                return
            paragraph = " ".join(prose_buffer).strip()
            units.extend(part.strip() for part in re.split(r"(?<=[.!?;:])\s+", paragraph) if part.strip())
            prose_buffer = []

        for raw_line in normalized.splitlines():
            line = raw_line.strip()
            if not line:
                flush_prose()
                continue
            if self._is_structured_line(line):
                flush_prose()
                units.append(line)
            else:
                prose_buffer.append(line)
        flush_prose()
        return units

    def _word_windows(self, words: list[str], max_words: int, overlap_words: int) -> list[str]:
        if not words:
            return []
        step = max(max_words - overlap_words, 1)
        windows: list[str] = []
        for start in range(0, len(words), step):
            window = words[start : start + max_words]
            if window:
                windows.append(" ".join(window))
            if start + max_words >= len(words):
                break
        return windows

    def _normalize_text_for_chunking(self, text: str) -> str:
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in normalized.splitlines()]
        return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()

    def _split_inline_heading(self, line: str) -> tuple[str, str] | None:
        if ":" not in line:
            return None
        heading, remainder = line.split(":", 1)
        heading = heading.strip()
        remainder = remainder.strip()
        if not heading or len(heading.split()) > 8:
            return None
        if self._section_type(heading) == "general":
            return None
        return heading, remainder

    def _section_type(self, heading: str | None) -> str:
        if not heading:
            return "general"
        folded = self._fold_text(heading)
        folded = re.sub(r"^\s*(?:\d+(?:\.\d+)*[.)]?|[ivxlcdm]+[.)])\s+", "", folded).strip(": -")
        for section_type, aliases in MEDICAL_SECTION_ALIASES.items():
            if any(folded == alias or folded.startswith(f"{alias} ") for alias in aliases):
                return section_type
        return "general"

    def _chunk_profile(self, source_type: str, section_type: str) -> dict[str, int]:
        # Larger windows so retrieved context carries a self-contained clinical idea
        # instead of a one-sentence fragment (a major cause of thin, low-quality answers).
        # NOTE: changes only take effect after re-ingesting / rebuilding the index.
        if section_type in DRUG_SAFETY_SECTION_TYPES or source_type == "local_policy":
            return {"parent_size": 320, "parent_overlap": 48, "child_size": 120, "child_overlap": 24}
        if source_type == "clinical_note" or section_type in {"history", "assessment", "plan", "diagnosis"}:
            return {"parent_size": 400, "parent_overlap": 60, "child_size": 150, "child_overlap": 30}
        if source_type in {"guideline", "article", "patient_education"}:
            return {"parent_size": 640, "parent_overlap": 96, "child_size": 200, "child_overlap": 40}
        return {"parent_size": 500, "parent_overlap": 75, "child_size": 170, "child_overlap": 34}

    def _clinical_tags(self, text: str, section_type: str) -> list[str]:
        folded = self._fold_text(text)
        tags = {section_type} if section_type != "general" else set()
        tag_terms = {
            "medication": ("drug", "medication", "dose", "dosage", "tablet", "insulin", "warfarin", "aspirin", "thuoc", "lieu"),
            "emergency": ("emergency", "urgent", "stroke", "chest pain", "sepsis", "cap cuu", "dot quy", "dau nguc"),
            "lab": ("laboratory", "hba1c", "creatinine", "glucose", "xet nghiem"),
            "imaging": ("xray", "x-quang", "ct", "mri", "ultrasound", "radiology"),
            "contraindication": ("contraindication", "do not use", "chong chi dinh"),
            "adverse_event": ("adverse", "side effect", "tac dung phu", "phan ung co hai"),
        }
        for tag, aliases in tag_terms.items():
            if any(alias in folded for alias in aliases):
                tags.add(tag)
        if self._has_dosage(text):
            tags.add("dosage")
            tags.add("medication")
        if LAB_VALUE_RE.search(text):
            tags.add("lab")
        return sorted(tags)

    def _is_structured_line(self, line: str) -> bool:
        if TABLE_OR_LIST_RE.match(line):
            return True
        if "\t" in line or line.count("|") >= 2:
            return True
        if DOSAGE_RE.search(line):
            return True
        return False

    def _has_table_or_list(self, text: str) -> bool:
        return any(self._is_structured_line(line) for line in text.splitlines())

    def _has_dosage(self, text: str) -> bool:
        return bool(DOSAGE_RE.search(text))

    def _join_units(self, units: list[str]) -> str:
        return "\n".join(unit.strip() for unit in units if unit.strip())

    def _tail_units_for_overlap(self, units: list[str], overlap_words: int) -> list[str]:
        if overlap_words <= 0:
            return []
        selected: list[str] = []
        word_count = 0
        for unit in reversed(units):
            unit_count = len(unit.split())
            if selected and word_count + unit_count > overlap_words:
                break
            selected.append(unit)
            word_count += unit_count
            if word_count >= overlap_words:
                break
        return list(reversed(selected))

    def _unit_word_count(self, units: list[str]) -> int:
        return sum(len(unit.split()) for unit in units)

    def _fold_text(self, text: str) -> str:
        normalized = unicodedata.normalize("NFKD", text.lower())
        ascii_text = "".join(ch for ch in normalized if not unicodedata.combining(ch))
        ascii_text = ascii_text.replace("đ", "d").replace("Đ", "d")
        return re.sub(r"\s+", " ", ascii_text).strip()

    def _refresh_child_index(self, index: dict[str, Any]) -> None:
        children: list[dict[str, Any]] = []
        document_frequency: Counter[str] = Counter()
        for parent in index["parent_chunks"].values():
            parent_children = self._make_child_chunks(parent)
            children.extend(parent_children)
            for token in set(token for child in parent_children for token in child["tokens"]):
                document_frequency[token] += 1

        index["child_chunks"] = children
        index["child_chunks_by_id"] = {child["id"]: child for child in children}
        index["document_frequency"] = dict(document_frequency)
        avg_len = sum(len(child["tokens"]) for child in children) / max(len(children), 1)
        index["stats"] = {
            "document_count": len(index["documents"]),
            "parent_count": len(index["parent_chunks"]),
            "child_count": len(children),
            "avg_child_token_count": avg_len,
            "retrieval_backend": self.settings.retrieval_backend,
            "embedding_model": self.settings.embedding_model,
            "chunking_strategy": "medical_structure_parent_child_v3",
        }
        self._refresh_dense_index(index)
        self._refresh_qdrant_index(index)

    def _remove_document(self, index: dict[str, Any], document_id: str) -> None:
        index["documents"].pop(document_id, None)
        index["parent_chunks"] = {
            parent_id: parent
            for parent_id, parent in index["parent_chunks"].items()
            if parent["document_id"] != document_id
        }

    def _context_from_child(
        self,
        parent: dict[str, Any],
        child: dict[str, Any],
        score: float,
        matched_terms: list[str],
    ) -> dict[str, Any]:
        snippet = child.get("snippet") or child.get("content", "")[:420]
        return {
            "id": child["id"],
            "parent_id": parent["id"],
            "child_id": child["id"],
            "source": parent["source"],
            "source_type": parent["source_type"],
            "section": parent["section"],
            "page": parent.get("page"),
            "snippet": snippet,
            "content": parent["content"],
            "citation": self._citation(parent, snippet),
            "score": round(float(score), 4),
            "matched_terms": matched_terms,
            "retrieval_granularity": "child_to_parent",
            "section_type": child.get("section_type") or parent.get("metadata", {}).get("section_type"),
            "clinical_tags": child.get("clinical_tags") or parent.get("metadata", {}).get("clinical_tags", []),
            "has_table": child.get("has_table", False) or parent.get("metadata", {}).get("has_table", False),
            "has_dosage": child.get("has_dosage", False) or parent.get("metadata", {}).get("has_dosage", False),
            "chunk_role": child.get("chunk_role") or parent.get("metadata", {}).get("chunk_role"),
        }

    def _merge_hybrid_results(
        self,
        sparse_results: list[dict[str, Any]],
        dense_results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        merged: dict[str, dict[str, Any]] = {}
        max_sparse = max((float(item.get("sparse_score", item.get("score", 0))) for item in sparse_results), default=1.0)
        max_dense = max((float(item.get("dense_score", item.get("score", 0))) for item in dense_results), default=1.0)

        for item in sparse_results:
            key = item["parent_id"]
            entry = dict(item)
            entry["hybrid_sparse_component"] = float(item.get("sparse_score", item.get("score", 0))) / max(max_sparse, 1e-6)
            entry["hybrid_dense_component"] = 0.0
            merged[key] = entry

        for item in dense_results:
            key = item["parent_id"]
            dense_component = float(item.get("dense_score", item.get("score", 0))) / max(max_dense, 1e-6)
            if key not in merged:
                entry = dict(item)
                entry["hybrid_sparse_component"] = 0.0
                entry["hybrid_dense_component"] = dense_component
                merged[key] = entry
            else:
                merged[key]["hybrid_dense_component"] = max(merged[key].get("hybrid_dense_component", 0.0), dense_component)
                merged[key]["dense_score"] = item.get("dense_score")
                merged[key]["dense_rank"] = item.get("dense_rank")

        for item in merged.values():
            hybrid_score = (
                self.settings.sparse_weight * item.get("hybrid_sparse_component", 0.0)
                + self.settings.dense_weight * item.get("hybrid_dense_component", 0.0)
            )
            item["score"] = round(hybrid_score, 4)
            item["retrieval_backend"] = "hybrid_faiss_dense_sparse"

        threshold = self.settings.retrieval_score_threshold
        results = [item for item in merged.values() if float(item.get("score", 0)) >= threshold]
        return sorted(results, key=lambda item: item["score"], reverse=True)

    def _ensure_dense_index(self, index: dict[str, Any]) -> bool:
        if not self.faiss_index_path.exists() or not self.faiss_metadata_path.exists():
            self._refresh_dense_index(index)
        if not self.faiss_index_path.exists() or not self.faiss_metadata_path.exists():
            return False
        try:
            metadata = json.loads(self.faiss_metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            self._refresh_dense_index(index)
            metadata = json.loads(self.faiss_metadata_path.read_text(encoding="utf-8"))
        if (
            metadata.get("child_count") != len(index["child_chunks"])
            or metadata.get("embedding_model") != self.settings.embedding_model
        ):
            self._refresh_dense_index(index)
        return self.faiss_index_path.exists() and self.faiss_metadata_path.exists()

    def _qdrant_search(
        self,
        index: dict[str, Any],
        query: str,
        source_filter: str | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        status = index.get("stats", {}).get("qdrant_status")
        if status != "ready":
            with self._index_lock:
                # ToolNode may execute multiple retrieval tools concurrently.
                # Recheck after taking the lock so only one call refreshes and
                # persists the shared index.
                status = index.get("stats", {}).get("qdrant_status")
                if status != "ready":
                    self._refresh_qdrant_index(index)
                    self._save(index)
        results = self._qdrant_service.search(query=query, source_filter=source_filter, limit=limit)
        if not results:
            return []

        parents = index["parent_chunks"]
        enriched: list[dict[str, Any]] = []
        for result in results:
            parent = parents.get(result.get("parent_id"))
            if not parent:
                enriched.append(result)
                continue
            context = self._context_from_child(
                parent=parent,
                child={
                    "id": result["id"],
                    "parent_id": result["parent_id"],
                    "snippet": result["snippet"],
                    "content": result.get("content") or result["snippet"],
                    "section_type": result.get("section_type"),
                    "clinical_tags": result.get("clinical_tags", []),
                    "has_table": result.get("has_table", False),
                    "has_dosage": result.get("has_dosage", False),
                    "chunk_role": result.get("chunk_role"),
                },
                score=result.get("score", 0.0),
                matched_terms=[],
            )
            context["retrieval_backend"] = result.get("retrieval_backend")
            context["qdrant_mode"] = result.get("qdrant_mode")
            enriched.append(context)
        return enriched[:limit]

    def _refresh_qdrant_index(self, index: dict[str, Any]) -> None:
        if self.settings.retrieval_backend != "qdrant_hybrid":
            index["stats"]["qdrant_status"] = "disabled_by_config"
            return
        status = self._qdrant_service.index_children(index.get("child_chunks", []), force_recreate=True)
        index["stats"].update(status)

    def _refresh_dense_index(self, index: dict[str, Any]) -> None:
        if self.settings.retrieval_backend not in {"hybrid_faiss", "faiss"}:
            index["stats"]["vector_status"] = "disabled_by_config"
            return
        if faiss is None or np is None or SentenceTransformer is None:
            index["stats"]["vector_status"] = "disabled_missing_faiss_or_sentence_transformers"
            return
        children = index.get("child_chunks", [])
        if not children:
            index["stats"]["vector_status"] = "no_child_chunks"
            return
        try:
            embeddings = self._encode_texts([child["content"] for child in children])
            dense_index = faiss.IndexFlatIP(embeddings.shape[1])
            dense_index.add(embeddings)
            self.vector_store_path.mkdir(parents=True, exist_ok=True)
            faiss.write_index(dense_index, str(self.faiss_index_path))
            self.faiss_metadata_path.write_text(
                json.dumps(
                    {
                        "embedding_model": self.settings.embedding_model,
                        "child_count": len(children),
                        "child_ids": [child["id"] for child in children],
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            index["stats"]["vector_status"] = "ready_faiss_dense"
            index["stats"]["dense_dimension"] = int(embeddings.shape[1])
        except Exception as exc:
            index["stats"]["vector_status"] = f"dense_index_failed:{type(exc).__name__}"

    def _encode_texts(self, texts: list[str]):
        model = self._load_dense_model()
        embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(embeddings, dtype="float32")

    def _load_dense_model(self):
        if self._dense_model is None:
            model_name = self.settings.embedding_model
            if model_name.startswith("sentence-transformers/"):
                model_name = model_name.split("/", 1)[1]
            try:
                self._dense_model = SentenceTransformer(model_name, local_files_only=True)
            except TypeError:
                self._dense_model = SentenceTransformer(model_name)
        return self._dense_model

    def _citation(self, parent: dict[str, Any], snippet: str) -> dict[str, Any]:
        return {
            "source": parent["source"],
            "section": parent["section"],
            "page": parent.get("page"),
            "source_type": parent["source_type"],
            "snippet": snippet,
        }

    def _dedupe_by_parent(self, scored: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen: set[str] = set()
        deduped: list[dict[str, Any]] = []
        for item in scored:
            key = item["parent_id"]
            if key in seen:
                continue
            seen.add(key)
            deduped.append(item)
        return deduped

    def _empty_index(self) -> dict[str, Any]:
        return {
            "version": self.INDEX_VERSION,
            "documents": {},
            "parent_chunks": {},
            "child_chunks": [],
            "child_chunks_by_id": {},
            "document_frequency": {},
            "stats": {},
        }

    def _save(self, index: dict[str, Any]) -> None:
        with self._index_lock:
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path: Path | None = None
            try:
                # A unique file prevents concurrent workers or rolling Railway
                # deployments from replacing the same shared `.tmp` path.
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=self.index_path.parent,
                    prefix=f".{self.index_path.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as handle:
                    temporary_path = Path(handle.name)
                    json.dump(index, handle, ensure_ascii=False, indent=2)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary_path, self.index_path)
            finally:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)

    def _tokens(self, text: str) -> list[str]:
        # Diacritic-folded Vietnamese tokenization so "tăng huyết áp" and the
        # no-diacritic "tang huyet ap" both match indexed Vietnamese content.
        return vi_tokenize(text, stopwords=STOPWORDS, min_len=3)

    @staticmethod
    def _stable_id(value: str) -> str:
        return hashlib.sha256(value.encode("utf-8")).hexdigest()[:20]
