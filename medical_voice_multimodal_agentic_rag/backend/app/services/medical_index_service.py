import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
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


class MedicalLexicalIndexService:
    """Small local parent-child retrieval index.

    This is intentionally dependency-light so the project has a working RAG
    engine before FAISS/Qdrant and embedding models are introduced.
    """

    INDEX_VERSION = 2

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
        self._dense_model = None
        self._qdrant_service = QdrantHybridService(project_root=self.project_root)

    def search(self, query: str, source_filter: str | None = None, limit: int = 5) -> list[dict[str, Any]]:
        index = self.load_or_build()
        query_tokens = self._tokens(query)
        if not query_tokens:
            return []

        if self.settings.retrieval_backend == "qdrant_hybrid":
            qdrant_results = self._qdrant_search(index, query, source_filter, limit)
            if qdrant_results:
                return qdrant_results
            if self.settings.require_api_services:
                return []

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

    def list_documents(self) -> list[dict[str, Any]]:
        return list(self.load_or_build()["documents"].values())

    def stats(self) -> dict[str, Any]:
        stats = dict(self.load_or_build()["stats"])
        if self.settings.require_api_services:
            missing: list[str] = []
            if not self.settings.openai_api_key:
                missing.append("OPENAI_API_KEY")
            if not self.settings.qdrant_url:
                missing.append("QDRANT_URL")
            if missing:
                stats["qdrant_status"] = f"missing_api_service_config:{','.join(missing)}"
                stats["qdrant_mode"] = "qdrant_cloud_required"
                stats["embedding_provider"] = self.settings.embedding_provider
        return stats

    def rebuild(self) -> dict[str, Any]:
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
        if self._index is not None:
            return self._index
        if self.index_path.exists():
            with self.index_path.open("r", encoding="utf-8") as handle:
                loaded = json.load(handle)
            required_keys = {"documents", "parent_chunks", "child_chunks", "child_chunks_by_id", "document_frequency", "stats"}
            if loaded.get("version") == self.INDEX_VERSION and required_keys.issubset(loaded.keys()):
                self._index = loaded
                return loaded
        return self.rebuild()

    def _seed_documents(self) -> list[dict[str, Any]]:
        documents = [
            {
                "document_id": "demo-medical-reference",
                "source": "demo_medical_reference.md",
                "source_type": "guideline",
                "text": (
                    "Hypertension reference. Blood pressure assessment should use repeated measurements, "
                    "risk factors, symptoms, medication history, and clinician judgment. Emergency symptoms "
                    "such as chest pain, severe shortness of breath, neurologic deficit, or severe headache "
                    "require urgent medical evaluation."
                ),
                "section_prefix": "Hypertension",
                "metadata": {"seed": True},
            },
            {
                "document_id": "demo-medication-safety",
                "source": "demo_medication_safety.md",
                "source_type": "local_policy",
                "text": (
                    "Medication safety policy. Medication dose changes should be reviewed by a licensed "
                    "clinician or pharmacist, especially for high-alert medications, anticoagulants, insulin, "
                    "opioids, pediatric dosing, renal dosing, pregnancy, or drug interactions. The assistant "
                    "must not provide a definitive dose-change order."
                ),
                "section_prefix": "Medication Safety",
                "metadata": {"seed": True},
            },
        ]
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
        parent_texts = self._split_parent_sections(text)
        parents: list[dict[str, Any]] = []
        for index, parent_text in enumerate(parent_texts):
            parent_id = self._stable_id(f"{document_id}:parent:{index}:{parent_text[:80]}")
            parents.append(
                {
                    "id": parent_id,
                    "document_id": document_id,
                    "source": source,
                    "source_type": source_type,
                    "section": section_prefix if len(parent_texts) == 1 else f"{section_prefix} / part {index + 1}",
                    "page": metadata.get("page"),
                    "content": parent_text,
                    "metadata": metadata,
                }
            )
        return parents

    def _split_parent_sections(self, text: str) -> list[str]:
        cleaned = re.sub(r"\s+", " ", text).strip()
        if not cleaned:
            return []
        words = cleaned.split()
        parent_size = 320
        overlap = 60
        parents: list[str] = []
        step = parent_size - overlap
        for start in range(0, len(words), step):
            window = words[start : start + parent_size]
            if window:
                parents.append(" ".join(window))
            if start + parent_size >= len(words):
                break
        return parents or [cleaned]

    def _make_child_chunks(self, parent: dict[str, Any]) -> list[dict[str, Any]]:
        words = parent["content"].split()
        child_size = 110
        overlap = 25
        step = child_size - overlap
        chunks: list[dict[str, Any]] = []
        for index, start in enumerate(range(0, len(words), step)):
            child_words = words[start : start + child_size]
            if not child_words:
                continue
            content = " ".join(child_words)
            child_id = self._stable_id(f"{parent['id']}:child:{index}:{content[:80]}")
            chunks.append(
                {
                    "id": child_id,
                    "parent_id": parent["id"],
                    "document_id": parent["document_id"],
                    "source": parent["source"],
                    "source_type": parent["source_type"],
                    "section": parent["section"],
                    "snippet": content[:420],
                    "content": content,
                    "tokens": self._tokens(content),
                }
            )
            if start + child_size >= len(words):
                break
        return chunks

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
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        with self.index_path.open("w", encoding="utf-8") as handle:
            json.dump(index, handle, ensure_ascii=False, indent=2)

    def _tokens(self, text: str) -> list[str]:
        # Diacritic-folded Vietnamese tokenization so "tăng huyết áp" and the
        # no-diacritic "tang huyet ap" both match indexed Vietnamese content.
        return vi_tokenize(text, stopwords=STOPWORDS, min_len=3)

    @staticmethod
    def _stable_id(value: str) -> str:
        return hashlib.sha256(value.encode("utf-8")).hexdigest()[:20]
