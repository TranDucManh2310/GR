import json
import uuid
from pathlib import Path

from app.config import get_settings
from app.schemas import CacheRecord, ChatResponse
from app.services.phi_filter_service import PhiFilterService


class SemanticCacheService:
    def __init__(self):
        self.settings = get_settings()
        self.phi_filter = PhiFilterService()

    def list_records(self) -> list[CacheRecord]:
        return [CacheRecord(**item) for item in self._load()]

    def find(self, query: str, source_filter: str | None = None) -> CacheRecord | None:
        normalized = self._normalize(query)
        for item in self._load():
            if item.get("normalized_query") == normalized and item.get("source_filter") == source_filter:
                return CacheRecord(**item)
        return None

    def add(self, query: str, source_filter: str | None, response: ChatResponse) -> str:
        records = self._load()
        cache_id = str(uuid.uuid4())
        safe_query = self.phi_filter.redact(query)
        response.id = cache_id
        records.append(
            {
                "id": cache_id,
                "query": safe_query,
                "normalized_query": self._normalize(query),
                "source_filter": source_filter,
                "response": response.model_dump(mode="json"),
                "likes": 0,
                "dislikes": 0,
            }
        )
        self._save(records)
        return cache_id

    def add_feedback(self, cache_id: str, is_like: bool) -> bool:
        records = self._load()
        for item in records:
            if item.get("id") == cache_id:
                key = "likes" if is_like else "dislikes"
                item[key] = int(item.get(key, 0)) + 1
                self._save(records)
                return True
        return False

    def edit_response(self, cache_id: str, new_answer: str) -> bool:
        records = self._load()
        for item in records:
            if item.get("id") == cache_id:
                item["response"]["answer"] = new_answer
                self._save(records)
                return True
        return False

    def _normalize(self, query: str) -> str:
        return " ".join(query.lower().split())

    def _path(self) -> Path:
        return Path(self.settings.cache_store_path)

    def _load(self) -> list[dict]:
        path = self._path()
        if not path.exists():
            return []
        return json.loads(path.read_text(encoding="utf-8"))

    def _save(self, records: list[dict]) -> None:
        path = self._path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
