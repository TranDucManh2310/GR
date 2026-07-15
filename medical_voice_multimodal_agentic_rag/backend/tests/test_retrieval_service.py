from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch


BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.medical_index_service import MedicalLexicalIndexService
from app.services.retrieval_service import RetrievalService
from app.services.vietnamese import tokenize


class _FakeIndexService:
    def __init__(self, results):
        self._results = list(results)

    def search(self, query: str, source_filter: str | None = None, limit: int = 5):
        return list(self._results[:limit])

    def _tokens(self, text: str) -> list[str]:
        return tokenize(text)


class _NoopReranker:
    def rerank(self, query, candidates, limit):
        return candidates


def _candidate(
    *,
    source: str,
    source_type: str,
    section: str,
    snippet: str,
    content: str,
    score: float,
    section_type: str = "general",
    clinical_tags: list[str] | None = None,
    chunk_role: str = "clinical_context_child",
) -> dict:
    return {
        "id": f"{source}-{section}",
        "parent_id": f"parent-{source}-{section}",
        "child_id": f"child-{source}-{section}",
        "source": source,
        "source_type": source_type,
        "section": section,
        "page": None,
        "snippet": snippet,
        "content": content,
        "citation": {
            "source": source,
            "section": section,
            "page": None,
            "source_type": source_type,
            "snippet": snippet,
        },
        "score": score,
        "matched_terms": [],
        "retrieval_granularity": "child_to_parent",
        "section_type": section_type,
        "clinical_tags": clinical_tags or [],
        "has_table": False,
        "has_dosage": "dosage" in section_type or "dosage" in (clinical_tags or []),
        "chunk_role": chunk_role,
    }


class RetrievalServiceTest(unittest.TestCase):
    def _service(self) -> RetrievalService:
        results = [
            _candidate(
                source="Medication Safety",
                source_type="local_policy",
                section="General safe medication use",
                snippet="Dung thuoc dung lieu and monitor interactions carefully.",
                content="General medication safety. Dung thuoc dung lieu and monitor interactions carefully.",
                score=19.0,
                clinical_tags=["medication"],
            ),
            _candidate(
                source="Stroke Guideline",
                source_type="guideline",
                section="Aspirin after thrombolysis",
                snippet="Aspirin 100-300mg after thrombolysis.",
                content="Aspirin 100-300mg after thrombolysis.",
                score=6.0,
                section_type="dosage",
                clinical_tags=["medication", "dosage"],
                chunk_role="drug_safety_child",
            ),
            _candidate(
                source="Dengue Guideline",
                source_type="guideline",
                section="Avoid aspirin in dengue",
                snippet="Do not use aspirin in dengue because of bleeding risk.",
                content="Do not use aspirin in dengue because of bleeding risk.",
                score=5.5,
                section_type="warnings",
                clinical_tags=["medication", "contraindication"],
                chunk_role="drug_safety_child",
            ),
        ]
        service = RetrievalService(index_service=_FakeIndexService(results))
        service.reranker_service = _NoopReranker()
        return service

    def test_medication_query_prefers_exact_drug_mentions(self):
        service = self._service()

        results = service.search("Thuoc aspirin dung de lam gi?", limit=3)

        self.assertEqual(results[0]["source"], "Stroke Guideline")
        self.assertIn("aspirin", results[0]["snippet"].lower())
        self.assertGreaterEqual(results[0]["score"], results[1]["score"])

    def test_check_drug_info_avoids_generic_medication_boilerplate(self):
        service = self._service()

        result = service.check_drug_info("aspirin")

        self.assertIsNotNone(result["matched_context"])
        self.assertEqual(result["matched_context"]["source"], "Stroke Guideline")

    def test_concurrent_index_saves_use_distinct_atomic_temp_files(self):
        with tempfile.TemporaryDirectory() as directory:
            index_path = Path(directory) / "medical_lexical_index.json"
            first_service = MedicalLexicalIndexService(index_path=index_path)
            second_service = MedicalLexicalIndexService(index_path=index_path)
            first_index = first_service._empty_index()
            second_index = second_service._empty_index()
            first_index["stats"] = {"writer": "first"}
            second_index["stats"] = {"writer": "second"}

            barrier = threading.Barrier(2)
            source_paths: list[Path] = []
            source_paths_lock = threading.Lock()
            real_replace = __import__("os").replace

            def synchronized_replace(source, destination):
                with source_paths_lock:
                    source_paths.append(Path(source))
                barrier.wait(timeout=5)
                real_replace(source, destination)

            with patch(
                "app.services.medical_index_service.os.replace",
                side_effect=synchronized_replace,
            ):
                with ThreadPoolExecutor(max_workers=2) as executor:
                    futures = [
                        executor.submit(first_service._save, first_index),
                        executor.submit(second_service._save, second_index),
                    ]
                    for future in futures:
                        future.result(timeout=10)

            self.assertEqual(len(source_paths), 2)
            self.assertEqual(len(set(source_paths)), 2)
            saved = json.loads(index_path.read_text(encoding="utf-8"))
            self.assertIn(saved["stats"]["writer"], {"first", "second"})
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
