import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.services.phi_filter_service import PhiFilterService


class AuditLogService:
    def __init__(self):
        self.settings = get_settings()
        self.phi_filter = PhiFilterService()

    def write_event(self, event_type: str, payload: dict[str, Any]) -> None:
        path = Path(self.settings.audit_log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "ts": datetime.now(UTC).isoformat(),
            "event_type": event_type,
            "payload": self._redact_payload(payload),
        }
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _redact_payload(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.phi_filter.redact(value)
        if isinstance(value, dict):
            return {k: self._redact_payload(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._redact_payload(item) for item in value]
        return value
