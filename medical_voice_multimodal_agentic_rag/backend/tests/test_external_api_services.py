from pathlib import Path
import asyncio
import sys
from types import SimpleNamespace
import unittest

import httpx


BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import get_settings
from app.schemas import SafetyCategory
from app.services.document_ai_service import DocumentAIService
from app.services.phi_filter_service import PhiFilterService
from app.services.safety_triage_service import ExternalSafetyResult, SafetyTriageService
from app.services.service_errors import ServiceConfigurationError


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


class _FakeAzureLanguageClient:
    async def post(self, url, headers, json):
        document = json["analysisInput"]["documents"][0]
        name = "Nguyễn Văn An"
        begin = document["text"].index(name)
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "results": {
                    "documents": [
                        {
                            "id": document["id"],
                            "entities": [
                                {
                                    "category": "Person",
                                    "offset": begin,
                                    "length": len(name),
                                    "confidenceScore": 0.99,
                                }
                            ],
                        }
                    ],
                    "errors": [],
                }
            },
        )


class _FakeAzureDocumentClient:
    async def post(self, url, headers, content):
        endpoint = url.split("/documentintelligence/", 1)[0]
        return httpx.Response(
            202,
            request=httpx.Request("POST", url),
            headers={"operation-location": f"{endpoint}/documentintelligence/operations/test-operation"},
        )

    async def get(self, url, headers):
        return httpx.Response(
            200,
            request=httpx.Request("GET", url),
            json={
                "status": "succeeded",
                "analyzeResult": {
                    "content": "Hướng dẫn dùng thuốc theo đơn của bác sĩ.",
                },
            },
        )


class _FakeOpenAIResponses:
    def __init__(self):
        self.last_create = None

    async def parse(self, **kwargs):
        return SimpleNamespace(
            output_parsed=SimpleNamespace(
                entities=[SimpleNamespace(text="Nguyễn Văn An", category="PERSON")]
            )
        )

    async def create(self, **kwargs):
        self.last_create = kwargs
        return SimpleNamespace(output_text="Hướng dẫn dùng thuốc theo đơn của bác sĩ.")


class _FakeOpenAIClient:
    def __init__(self):
        self.responses = _FakeOpenAIResponses()


class _FlaggingSafetyService(SafetyTriageService):
    async def _moderate_openai(self, text: str) -> ExternalSafetyResult:
        return ExternalSafetyResult(flagged=True, categories=["self-harm/intent"])


class _FailingSafetyService(SafetyTriageService):
    def __init__(self, error: Exception):
        super().__init__()
        self.error = error

    async def _moderate_openai(self, text: str) -> ExternalSafetyResult:
        raise self.error


class RateLimitError(Exception):
    def __init__(
        self,
        *,
        code: str | None = None,
        body: dict | None = None,
        status_code: int = 429,
        request_id: str | None = None,
    ):
        super().__init__("OpenAI request failed")
        self.code = code
        self.body = body
        self.status_code = status_code
        self.request_id = request_id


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
            "openai_phi_model": settings.openai_phi_model,
            "openai_document_model": settings.openai_document_model,
            "aws_access_key_id": settings.aws_access_key_id,
            "aws_secret_access_key": settings.aws_secret_access_key,
            "aws_region": settings.aws_region,
            "phi_confidence_threshold": settings.phi_confidence_threshold,
            "phi_language": settings.phi_language,
            "azure_language_endpoint": settings.azure_language_endpoint,
            "azure_language_api_key": settings.azure_language_api_key,
            "azure_document_intelligence_endpoint": settings.azure_document_intelligence_endpoint,
            "azure_document_intelligence_api_key": settings.azure_document_intelligence_api_key,
            "azure_document_intelligence_model": settings.azure_document_intelligence_model,
        }
        settings.require_api_services = True
        settings.openai_api_key = "test-openai-key"
        settings.safety_provider = "openai_moderation"
        settings.safety_moderation_model = "test-moderation"
        settings.phi_provider = "aws_comprehend_medical"
        settings.document_ai_provider = "aws_textract"
        settings.openai_phi_model = "test-openai-phi"
        settings.openai_document_model = "test-openai-document"
        settings.aws_access_key_id = "test-aws-key"
        settings.aws_secret_access_key = "test-aws-secret"
        settings.aws_region = "us-east-1"
        settings.phi_confidence_threshold = 0.75
        settings.phi_language = "vi"
        settings.azure_language_endpoint = "https://test-language.cognitiveservices.azure.com"
        settings.azure_language_api_key = "test-language-key"
        settings.azure_document_intelligence_endpoint = "https://test-doc.cognitiveservices.azure.com"
        settings.azure_document_intelligence_api_key = "test-doc-key"
        settings.azure_document_intelligence_model = "prebuilt-read"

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

    def test_phi_filter_uses_openai_structured_output_and_regex_layer(self):
        settings = get_settings()
        settings.phi_provider = "openai"
        service = PhiFilterService(client_factory=lambda: _FakeOpenAIClient())

        redacted, warnings = asyncio.run(
            service.redact_for_ingest(
                "Bệnh nhân Nguyễn Văn An, email an@example.com, CCCD: 001234567890"
            )
        )

        self.assertIn("[REDACTED_PERSON]", redacted)
        self.assertIn("[REDACTED_EMAIL]", redacted)
        self.assertIn("[REDACTED_NATIONAL_ID]", redacted)
        self.assertTrue(any("OpenAI" in warning for warning in warnings))

    def test_document_ai_uses_aws_textract_for_lines(self):
        service = DocumentAIService(client_factory=lambda: _FakeTextract())

        text, warnings = asyncio.run(service.extract_text(b"image-bytes", "scan.png"))

        self.assertIn("Patient education sheet", text)
        self.assertIn("Take medication only as prescribed.", text)
        self.assertTrue(any("AWS Textract" in warning for warning in warnings))

    def test_document_ai_uses_openai_responses_for_image_ocr(self):
        settings = get_settings()
        settings.document_ai_provider = "openai"
        client = _FakeOpenAIClient()
        service = DocumentAIService(client_factory=lambda: client)

        text, warnings = asyncio.run(service.extract_text(b"image-bytes", "don-thuoc.png"))

        self.assertIn("Hướng dẫn dùng thuốc", text)
        content = client.responses.last_create["input"][0]["content"]
        self.assertEqual(content[1]["type"], "input_image")
        self.assertTrue(content[1]["image_url"].startswith("data:image/png;base64,"))
        self.assertTrue(any("OpenAI" in warning for warning in warnings))

    def test_document_ai_uses_openai_file_input_for_pdf(self):
        settings = get_settings()
        settings.document_ai_provider = "openai"
        client = _FakeOpenAIClient()
        service = DocumentAIService(client_factory=lambda: client)

        asyncio.run(service.extract_text(b"%PDF-test", "scan.pdf"))

        content = client.responses.last_create["input"][0]["content"]
        self.assertEqual(content[1]["type"], "input_file")
        self.assertEqual(content[1]["detail"], "high")
        self.assertTrue(content[1]["file_data"].startswith("data:application/pdf;base64,"))

    def test_phi_filter_uses_azure_language_and_vietnamese_regex_layer(self):
        settings = get_settings()
        settings.phi_provider = "azure_ai_language"
        service = PhiFilterService(http_client_factory=lambda: _FakeAzureLanguageClient())

        redacted, warnings = asyncio.run(
            service.redact_for_ingest(
                "Bệnh nhân Nguyễn Văn An, email an@example.com, CCCD: 001234567890"
            )
        )

        self.assertIn("[REDACTED_PERSON]", redacted)
        self.assertIn("[REDACTED_EMAIL]", redacted)
        self.assertIn("[REDACTED_NATIONAL_ID]", redacted)
        self.assertTrue(any("Azure AI Language" in warning for warning in warnings))

    def test_document_ai_uses_azure_read_for_vietnamese_text(self):
        settings = get_settings()
        settings.document_ai_provider = "azure_document_intelligence"
        service = DocumentAIService(http_client_factory=lambda: _FakeAzureDocumentClient())

        text, warnings = asyncio.run(service.extract_text(b"image-bytes", "don-thuoc.png"))

        self.assertIn("Hướng dẫn dùng thuốc", text)
        self.assertTrue(any("Azure Document Intelligence" in warning for warning in warnings))

    def test_safety_provider_escalates_self_harm_to_emergency(self):
        service = _FlaggingSafetyService()

        finding = asyncio.run(service.assess("I want to hurt myself tonight"))

        self.assertEqual(finding.category, SafetyCategory.emergency)
        self.assertFalse(finding.allow_retrieval)
        self.assertTrue(any(reason.startswith("external_safety:") for reason in finding.reasons))

    def test_safety_provider_logs_insufficient_quota_details(self):
        service = _FailingSafetyService(
            RateLimitError(
                code="insufficient_quota",
                request_id="req_quota_123",
            )
        )

        with self.assertLogs("app.services.safety_triage_service", level="ERROR") as captured:
            with self.assertRaisesRegex(
                ServiceConfigurationError,
                r"code=insufficient_quota, status=429, request_id=req_quota_123",
            ):
                asyncio.run(service.assess("test input"))

        log_output = "\n".join(captured.output)
        self.assertIn("error_code=insufficient_quota", log_output)
        self.assertIn("status_code=429", log_output)
        self.assertIn("request_id=req_quota_123", log_output)
        self.assertNotIn("test input", log_output)

    def test_safety_provider_logs_nested_rate_limit_details(self):
        service = _FailingSafetyService(
            RateLimitError(
                body={"error": {"type": "rate_limit_exceeded"}},
                request_id="req_rate_456",
            )
        )

        with self.assertLogs("app.services.safety_triage_service", level="ERROR") as captured:
            with self.assertRaisesRegex(ServiceConfigurationError, r"code=rate_limit_exceeded"):
                asyncio.run(service.assess("another test input"))

        log_output = "\n".join(captured.output)
        self.assertIn("error_code=rate_limit_exceeded", log_output)
        self.assertIn("request_id=req_rate_456", log_output)
        self.assertNotIn("another test input", log_output)


if __name__ == "__main__":
    unittest.main()
