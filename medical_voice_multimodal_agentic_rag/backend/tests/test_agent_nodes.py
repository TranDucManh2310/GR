from pathlib import Path
import asyncio
import sys
import unittest


BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.agents.nodes import compress_context_node


class AgentNodesTest(unittest.TestCase):
    def test_compress_context_prefers_multiple_sources_and_builds_summary(self):
        state = {
            "retrieved_context": [
                {
                    "id": "a1",
                    "parent_id": "pa1",
                    "source": "Source A",
                    "section": "A1",
                    "snippet": "Evidence A1",
                    "content": "Evidence A1",
                    "score": 0.95,
                },
                {
                    "id": "a2",
                    "parent_id": "pa2",
                    "source": "Source A",
                    "section": "A2",
                    "snippet": "Evidence A2",
                    "content": "Evidence A2",
                    "score": 0.9,
                },
                {
                    "id": "a3",
                    "parent_id": "pa3",
                    "source": "Source A",
                    "section": "A3",
                    "snippet": "Evidence A3",
                    "content": "Evidence A3",
                    "score": 0.85,
                },
                {
                    "id": "b1",
                    "parent_id": "pb1",
                    "source": "Source B",
                    "section": "B1",
                    "snippet": "Evidence B1",
                    "content": "Evidence B1",
                    "score": 0.8,
                },
            ],
            "trace": {},
        }

        result = asyncio.run(compress_context_node(state))

        kept_sources = [item["source"] for item in result["retrieved_context"]]
        self.assertEqual(kept_sources.count("Source A"), 2)
        self.assertIn("Source B", kept_sources)
        self.assertIn("Source A", result["context_summary"])
        self.assertIn("Source B", result["context_summary"])


if __name__ == "__main__":
    unittest.main()
