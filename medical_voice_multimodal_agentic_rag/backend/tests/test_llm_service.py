from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import get_settings
from app.services.llm_service import LLMService, extract_message_text


class _FakeChatOpenAI:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class LLMServiceTest(unittest.TestCase):
    def setUp(self):
        settings = get_settings()
        self._original = {
            "llm_provider": settings.llm_provider,
            "openai_api_key": settings.openai_api_key,
            "openai_base_url": settings.openai_base_url,
            "chat_model": settings.chat_model,
            "openai_reasoning_effort": settings.openai_reasoning_effort,
        }
        settings.llm_provider = "openai"
        settings.openai_api_key = "test-openai-key"
        settings.openai_base_url = ""
        settings.chat_model = "gpt-5.5"
        settings.openai_reasoning_effort = "high"

    def tearDown(self):
        settings = get_settings()
        for key, value in self._original.items():
            setattr(settings, key, value)

    def test_openai_reasoning_model_uses_responses_api(self):
        with patch("app.services.llm_service.ChatOpenAI", _FakeChatOpenAI):
            model = LLMService().get_chat_model(temperature=0.0)

        self.assertIsNotNone(model)
        self.assertEqual(model.kwargs["model"], "gpt-5.5")
        self.assertEqual(model.kwargs["reasoning_effort"], "high")
        self.assertTrue(model.kwargs["use_responses_api"])
        self.assertEqual(model.kwargs["output_version"], "responses/v1")
        self.assertIsNone(model.kwargs["temperature"])

    def test_extract_message_text_handles_responses_api_content_blocks(self):
        message = SimpleNamespace(
            content=[
                {"type": "reasoning", "summary": []},
                {"type": "text", "text": "Bạn nên uống đủ nước."},
                {"type": "text", "text": "Đi khám nếu khó thở."},
            ]
        )

        self.assertEqual(
            extract_message_text(message),
            "Bạn nên uống đủ nước.\nĐi khám nếu khó thở.",
        )


if __name__ == "__main__":
    unittest.main()
