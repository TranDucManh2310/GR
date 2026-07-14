from pathlib import Path
import sys
import unittest


BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import Settings


class SettingsTest(unittest.TestCase):
    def test_product_defaults_require_external_api_services(self):
        settings = Settings(_env_file=None)

        self.assertTrue(settings.require_api_services)
        self.assertEqual(settings.retrieval_backend, "qdrant_hybrid")
        self.assertEqual(settings.embedding_provider, "openai")
        self.assertTrue(settings.use_llm_grounding_verifier)
        self.assertFalse(settings.use_nli_grounding_verifier)
        self.assertFalse(settings.local_reranker_enabled)
        self.assertEqual(settings.visual_embedding_provider, "voyage")
        self.assertEqual(settings.safety_provider, "openai_moderation")
        self.assertEqual(settings.chat_model, "gpt-5.6")
        self.assertEqual(settings.openai_reasoning_effort, "high")
        self.assertEqual(settings.reranker_provider, "cohere")
        self.assertEqual(settings.reranker_model, "rerank-v4.0-pro")
        self.assertEqual(settings.phi_provider, "openai")
        self.assertEqual(settings.openai_phi_model, "gpt-5.6")
        self.assertEqual(settings.phi_language, "vi")
        self.assertEqual(settings.document_ai_provider, "openai")
        self.assertEqual(settings.openai_document_model, "gpt-5.6")


if __name__ == "__main__":
    unittest.main()
