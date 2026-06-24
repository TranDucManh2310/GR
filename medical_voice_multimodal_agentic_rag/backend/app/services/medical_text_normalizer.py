import re

from app.schemas import ClinicalEntity, ClinicalEntityType
from app.services.vietnamese import normalize_nfc


MEDICATION_ALIASES = {
    "para": "paracetamol",
    "paracetamol": "paracetamol",
    "acetaminophen": "paracetamol",
    "aspirin": "aspirin",
    "insulin": "insulin",
    "warfarin": "warfarin",
}

SYMPTOM_ALIASES = {
    "đau ngực": "chest pain",
    "dau nguc": "chest pain",
    "khó thở": "shortness of breath",
    "kho tho": "shortness of breath",
    "sốt": "fever",
    "sot": "fever",
    "ho": "cough",
    "đau đầu": "headache",
    "dau dau": "headache",
}

DOSAGE_PATTERN = re.compile(r"\b\d+(\.\d+)?\s?(mg|mcg|g|ml|iu|units?|viên|ống|vien|ong)\b", re.IGNORECASE)


class MedicalTextNormalizer:
    @staticmethod
    def _contains_term(text: str, term: str) -> bool:
        return re.search(rf"\b{re.escape(term)}\b", text, flags=re.IGNORECASE) is not None

    def normalize(self, text: str) -> str:
        # Unify Vietnamese precomposed vs combining-mark encodings first.
        normalized = " ".join(normalize_nfc(text).strip().split())
        replacements = {
            "miligam": "mg",
            "mi li gam": "mg",
            "microgam": "mcg",
            "x quang": "X-quang",
        }
        for source, target in replacements.items():
            normalized = re.sub(source, target, normalized, flags=re.IGNORECASE)
        return normalized

    def extract_entities(self, text: str) -> list[ClinicalEntity]:
        normalized = text.lower()
        entities: list[ClinicalEntity] = []

        for surface, canonical in MEDICATION_ALIASES.items():
            if self._contains_term(normalized, surface):
                entities.append(
                    ClinicalEntity(
                        text=surface,
                        entity_type=ClinicalEntityType.medication,
                        normalized_text=canonical,
                        confidence=0.8,
                    )
                )

        for surface, canonical in SYMPTOM_ALIASES.items():
            if self._contains_term(normalized, surface):
                entities.append(
                    ClinicalEntity(
                        text=surface,
                        entity_type=ClinicalEntityType.symptom,
                        normalized_text=canonical,
                        confidence=0.75,
                    )
                )

        for match in DOSAGE_PATTERN.finditer(text):
            entities.append(
                ClinicalEntity(
                    text=match.group(0),
                    entity_type=ClinicalEntityType.dosage,
                    normalized_text=match.group(0).replace(" ", ""),
                    confidence=0.9,
                )
            )

        return entities
