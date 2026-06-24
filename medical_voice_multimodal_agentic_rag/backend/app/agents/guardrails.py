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
    return no_marks.replace("đ", "d")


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
