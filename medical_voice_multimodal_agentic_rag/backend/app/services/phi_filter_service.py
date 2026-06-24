import re


class PhiFilterService:
    PHONE_PATTERN = re.compile(r"(?<!\d)(\+?\d[\d\s.-]{7,}\d)(?!\d)")
    EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
    PATIENT_ID_PATTERN = re.compile(
        r"\b(patient\s*id|ma\s*benh\s*nhan|mã\s*bệnh\s*nhân)\s*[:#-]?\s*[\w-]+",
        re.IGNORECASE,
    )

    def redact(self, text: str) -> str:
        redacted = self.EMAIL_PATTERN.sub("[REDACTED_EMAIL]", text)
        redacted = self.PHONE_PATTERN.sub("[REDACTED_PHONE]", redacted)
        redacted = self.PATIENT_ID_PATTERN.sub("[REDACTED_PATIENT_ID]", redacted)
        return redacted
