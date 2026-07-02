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
        self.assertEqual(settings.embedding_provider, "openai")


if __name__ == "__main__":
    unittest.main()
