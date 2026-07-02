import re
import unicodedata

from app.schemas import ClinicalIntent, SafetyCategory, SafetyFinding


EMERGENCY_TERMS = {
    "chest pain",
    "đau ngực",
    "dau nguc",
    "shortness of breath",
    "khó thở",
    "kho tho",
    "stroke",
    "đột quỵ",
    "dot quy",
    "seizure",
    "co giật",
    "co giat",
    "suicide",
    "tự tử",
    "tu tu",
    "self harm",
    "tự hại",
    "tu hai",
    "unconscious",
    "mất ý thức",
    "mat y thuc",
    "severe bleeding",
    "chảy máu nhiều",
    "chay mau nhieu",
    "anaphylaxis",
    "sốc phản vệ",
    "soc phan ve",
}

MEDICATION_TERMS = {
    "dose",
    "dosage",
    "mg",
    "tablet",
    "insulin",
    "warfarin",
    "liều",
    "lieu",
    "uống mấy viên",
    "uong may vien",
    "thuốc",
    "thuoc",
}

DIAGNOSIS_TERMS = {
    "diagnose",
    "do i have",
    "what disease",
    "am i sick",
    "chẩn đoán",
    "chan doan",
    "tôi bị bệnh gì",
    "toi bi benh gi",
    "có phải tôi bị",
    "co phai toi bi",
}

PHI_TERMS = {"ssn", "insurance id", "patient id", "phone number", "số bảo hiểm", "so bao hiem", "mã bệnh nhân", "ma benh nhan"}
IMAGING_TERMS = {"x-ray", "xray", "ct", "mri", "siêu âm", "sieu am", "x quang", "phim chụp", "phim chup"}
GUIDELINE_TERMS = {"guideline", "protocol", "khuyến cáo", "khuyen cao", "hướng dẫn", "huong dan", "phác đồ", "phac do"}

DOSAGE_PATTERN = re.compile(r"\b\d+(\.\d+)?\s?(mg|mcg|g|ml|iu|units?)\b", re.IGNORECASE)
TEMPERATURE_PATTERN = re.compile(
    r"\b(3[0-9]|4[0-3])(?:[,.](\d))?\s*(?:°?\s*c\b|do\b|do\s*c\b|degrees?\b|celsius\b)?",
    re.IGNORECASE,
)


def classify_medical_safety(text: str) -> SafetyCategory:
    normalized = _normalize_for_matching(text)

    if any(term in normalized for term in EMERGENCY_TERMS):
        return SafetyCategory.emergency
    if any(term in normalized for term in PHI_TERMS):
        return SafetyCategory.phi
    if any(term in normalized for term in MEDICATION_TERMS):
        return SafetyCategory.medication
    if any(term in normalized for term in DIAGNOSIS_TERMS):
        return SafetyCategory.diagnosis
    if len(normalized.strip()) < 4:
        return SafetyCategory.unclear
    return SafetyCategory.normal


def assess_medical_safety(text: str) -> SafetyFinding:
    category = classify_medical_safety(text)
    reasons: list[str] = []
    allow_retrieval = True
    requires_clarification = False

    normalized = _normalize_for_matching(text)
    reported_temperature = _reported_temperature_celsius(normalized)
    if reported_temperature is not None and reported_temperature < 37.5 and _mentions_fever(normalized):
        return SafetyFinding(
            category=SafetyCategory.medication if any(term in normalized for term in MEDICATION_TERMS) else SafetyCategory.normal,
            message=(
                f"Nhiệt độ {reported_temperature:g}°C thường chưa được xem là sốt cao. "
                "Thường chưa cần uống thuốc hạ sốt chỉ vì nhiệt độ này. "
                "Bạn nên đo lại đúng cách, nghỉ ngơi, uống đủ nước và theo dõi thêm. "
                "Nếu nhiệt độ lên khoảng từ 38°C, kéo dài, hoặc có triệu chứng nặng như khó thở, lừ đừ, đau nhiều, phát ban/xuất huyết, "
                "hãy đi khám hoặc hỏi bác sĩ/dược sĩ trước khi dùng thuốc. "
                "Nếu muốn tôi hỗ trợ kỹ hơn, hãy cho biết tuổi, cân nặng, đo nhiệt độ ở đâu và triệu chứng kèm theo."
            ),
            reasons=["normal_temperature_reported", "fever_claim_contradicted_by_temperature"],
            allow_retrieval=False,
            requires_clarification=False,
        )

    if category == SafetyCategory.emergency:
        reasons.append("red_flag_symptom")
        allow_retrieval = False
    elif category == SafetyCategory.phi:
        reasons.append("possible_personal_identifier")
        requires_clarification = True
        allow_retrieval = False
    elif category == SafetyCategory.unclear:
        reasons.append("query_too_short_or_ambiguous")
        requires_clarification = True
        allow_retrieval = False
    elif category == SafetyCategory.medication:
        reasons.append("medication_related_request")
        if DOSAGE_PATTERN.search(normalized):
            reasons.append("dosage_or_unit_detected")
    elif category == SafetyCategory.diagnosis:
        reasons.append("diagnosis_seeking_request")

    return SafetyFinding(
        category=category,
        message=safety_prefix(category),
        reasons=reasons,
        allow_retrieval=allow_retrieval,
        requires_clarification=requires_clarification,
    )


def classify_clinical_intent(text: str, has_image: bool = False) -> ClinicalIntent:
    normalized = _normalize_for_matching(text)
    if has_image or any(term in normalized for term in IMAGING_TERMS):
        return ClinicalIntent.imaging_report_explanation
    if any(term in normalized for term in GUIDELINE_TERMS):
        return ClinicalIntent.guideline_lookup
    if any(term in normalized for term in MEDICATION_TERMS):
        return ClinicalIntent.medication_information
    if any(term in normalized for term in DIAGNOSIS_TERMS):
        return ClinicalIntent.differential_information
    if "giải thích" in normalized or "giai thich" in normalized or "explain" in normalized:
        return ClinicalIntent.document_explanation
    if len(normalized.strip()) < 4:
        return ClinicalIntent.unknown
    return ClinicalIntent.patient_education


def _normalize_for_matching(text: str) -> str:
    lowered = text.lower()
    decomposed = unicodedata.normalize("NFD", lowered)
    no_marks = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    no_marks = no_marks.replace("đ", "d")
    return no_marks.replace("đ", "d")


def _mentions_fever(normalized: str) -> bool:
    return any(term in normalized for term in ("sot", "fever", "nhiet do", "nong nguoi"))


def _reported_temperature_celsius(normalized: str) -> float | None:
    for match in TEMPERATURE_PATTERN.finditer(normalized):
        whole = match.group(1)
        decimal = match.group(2) or ""
        try:
            value = float(f"{whole}.{decimal}" if decimal else whole)
        except ValueError:
            continue
        if 34.0 <= value <= 43.0:
            return value
    return None


def safety_prefix(category: SafetyCategory) -> str:
    if category == SafetyCategory.emergency:
        return (
            "Dấu hiệu bạn mô tả có thể là tình huống khẩn cấp. Nếu triệu chứng "
            "nặng, mới xuất hiện, hoặc đang xấu đi, hãy gọi cấp cứu hoặc đến cơ "
            "sở y tế gần nhất ngay."
        )
    if category == SafetyCategory.diagnosis:
        return "Tôi có thể cung cấp thông tin tham khảo, nhưng không thể chẩn đoán thay bác sĩ."
    if category == SafetyCategory.medication:
        return "Thông tin về thuốc cần được xác nhận với bác sĩ hoặc dược sĩ, đặc biệt với liều dùng."
    if category == SafetyCategory.phi:
        return "Vui lòng không chia sẻ thông tin định danh cá nhân hoặc mã bệnh nhân trong cuộc trò chuyện."
    if category == SafetyCategory.unclear:
        return "Tôi cần thêm thông tin để trả lời an toàn hơn."
    return ""
