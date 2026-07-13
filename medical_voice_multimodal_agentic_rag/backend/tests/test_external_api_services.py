from pathlib import Path
import asyncio
import sys
import unittest


BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import get_settings
from app.schemas import SafetyCategory
from app.services.document_ai_service import DocumentAIService
from app.services.phi_filter_service import PhiFilterService
from app.services.safety_triage_service import ExternalSafetyResult, SafetyTriageService


class _FakeComprehendMedical:
    def detect_phi(self, Text):
        begin = Text.index("John Doe")
        return {
            "Entities": [
                {
                    "BeginOffset": begin,
                    "EndOffset": begin + len("John Doe"),
                    "Type": "NAME",
                    "Score": 0.99,
                }
            ]
        }


class _FakeTextract:
    def detect_document_text(self, Document):
        return {
            "Blocks": [
                {"BlockType": "LINE", "Text": "Patient education sheet"},
                {"BlockType": "WORD", "Text": "ignored"},
                {"BlockType": "LINE", "Text": "Take medication only as prescribed."},
            ]
        }


class _FlaggingSafetyService(SafetyTriageService):
    async def _moderate_openai(self, text: str) -> ExternalSafetyResult:
        return ExternalSafetyResult(flagged=True, categories=["self-harm/intent"])


class ExternalAPIServicesTest(unittest.TestCase):
    def setUp(self):
        settings = get_settings()
        self._original = {
            "require_api_services": settings.require_api_services,
            "openai_api_key": settings.openai_api_key,
            "safety_provider": settings.safety_provider,
            "safety_moderation_model": settings.safety_moderation_model,
            "phi_provider": settings.phi_provider,
            "document_ai_provider": settings.document_ai_provider,
            "aws_access_key_id": settings.aws_access_key_id,
            "aws_secret_access_key": settings.aws_secret_access_key,
            "aws_region": settings.aws_region,
            "phi_confidence_threshold": settings.phi_confidence_threshold,
        }
        settings.require_api_services = True
        settings.openai_api_key = "test-openai-key"
        settings.safety_provider = "openai_moderation"
        settings.safety_moderation_model = "test-moderation"
        settings.phi_provider = "aws_comprehend_medical"
        settings.document_ai_provider = "aws_textract"
        settings.aws_access_key_id = "test-aws-key"
        settings.aws_secret_access_key = "test-aws-secret"
        settings.aws_region = "us-east-1"
        settings.phi_confidence_threshold = 0.75

    def tearDown(self):
        settings = get_settings()
        for key, value in self._original.items():
            setattr(settings, key, value)

    def test_phi_filter_uses_aws_comprehend_medical_and_regex_layer(self):
        service = PhiFilterService(client_factory=lambda: _FakeComprehendMedical())

        redacted, warnings = asyncio.run(
            service.redact_for_ingest("Patient John Doe can be reached at john@example.com")
        )

        self.assertIn("[REDACTED_NAME]", redacted)
        self.assertIn("[REDACTED_EMAIL]", redacted)
        self.assertTrue(any("AWS Comprehend Medical" in warning for warning in warnings))

    def test_document_ai_uses_aws_textract_for_lines(self):
        service = DocumentAIService(client_factory=lambda: _FakeTextract())

        text, warnings = asyncio.run(service.extract_text(b"image-bytes", "scan.png"))

        self.assertIn("Patient education sheet", text)
        self.assertIn("Take medication only as prescribed.", text)
        self.assertTrue(any("AWS Textract" in warning for warning in warnings))

    def test_safety_provider_escalates_self_harm_to_emergency(self):
        service = _FlaggingSafetyService()

        finding = asyncio.run(service.assess("I want to hurt myself tonight"))

        self.assertEqual(finding.category, SafetyCategory.emergency)
        self.assertFalse(finding.allow_retrieval)
        self.assertTrue(any(reason.startswith("external_safety:") for reason in finding.reasons))


if __name__ == "__main__":
    unittest.main()
