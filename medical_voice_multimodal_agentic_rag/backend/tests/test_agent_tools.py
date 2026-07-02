from pathlib import Path
import sys
import unittest


BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.agents.tools import MedicalToolFactory


class _CapturingRetrievalService:
    def __init__(self):
        self.calls = []

    def search_child_chunks(self, **kwargs):
        self.calls.append(("search_child_chunks", kwargs))
        return []

    def search_guidelines(self, **kwargs):
        self.calls.append(("search_guidelines", kwargs))
        return []


class MedicalToolFactoryTest(unittest.TestCase):
    def test_search_child_chunks_passes_source_filter(self):
        retrieval_service = _CapturingRetrievalService()
        factory = MedicalToolFactory(retrieval_service=retrieval_service)

        factory.search_child_chunks(query="aspirin", source_filter="Stroke Guideline", limit=3)

        self.assertEqual(
            retrieval_service.calls,
            [("search_child_chunks", {"query": "aspirin", "source_filter": "Stroke Guideline", "limit": 3})],
        )


if __name__ == "__main__":
    unittest.main()
