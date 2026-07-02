from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx

from app.config import get_settings
from app.services.service_errors import ServiceConfigurationError

try:
    import numpy as np
except Exception:  # pragma: no cover - optional dependency path
    np = None

try:
    from PIL import Image, ImageOps
except Exception:  # pragma: no cover - optional dependency path
    Image = None
    ImageOps = None


VOYAGE_MULTIMODAL_ENDPOINT = "https://api.voyageai.com/v1/multimodalembeddings"


class VisualSearchService:
    """API-backed native image-vector retrieval with lightweight late interaction.

    Model inference is performed by an external multimodal embedding API. The
    backend only performs image tiling and MaxSim scoring so production deploys
    do not depend on a local CLIP/SentenceTransformer model.
    """

    def __init__(self, project_root: Path | None = None):
        self.settings = get_settings()
        self.project_root = project_root or Path(__file__).resolve().parents[3]
        self.index_root = self.project_root / self.settings.visual_index_path
        self.index_path = self.index_root / "index.json"
        self.images_path = self.index_root / "images"

    def diagnostics(self) -> dict[str, Any]:
        records = self._load_index(silent=True)
        return {
            "enabled": self.settings.visual_search_enabled,
            "available": self.available(),
            "provider": self.settings.visual_embedding_provider,
            "model": self.settings.visual_embedding_model,
            "missing_dependencies": self._missing_dependencies(),
            "missing_api_config": self._missing_api_config(),
            "late_interaction_grid": self.settings.visual_late_interaction_grid,
            "top_k": self.settings.visual_top_k,
            "min_score": self.settings.visual_min_score,
            "asset_count": len(records),
            "index_path": str(self.index_path),
        }

    def available(self) -> bool:
        return bool(
            self.settings.visual_search_enabled
            and not self._missing_dependencies()
            and not self._missing_api_config()
        )

    def list_assets(self) -> list[dict[str, Any]]:
        records = self._load_index(silent=True)
        return [self._public_asset(record) for record in records.values()]

    def index_image(
        self,
        image_bytes: bytes,
        *,
        filename: str,
        source: str | None = None,
        mime_type: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._ensure_ready()
        image = self._open_image(image_bytes)
        asset_id = self._asset_id(image_bytes, filename)
        extension = self._extension(filename, mime_type)
        self.images_path.mkdir(parents=True, exist_ok=True)
        image_path = self.images_path / f"{asset_id}{extension}"
        image_path.write_bytes(image_bytes)

        data_urls, roles = self._image_data_urls(image)
        asset_text = self._asset_text(source=source, filename=filename, metadata=metadata or {})
        contents = [
            self._multimodal_content(image_data_url=data_url, text=asset_text if role == "full" else None)
            for data_url, role in zip(data_urls, roles)
        ]
        vectors = self._embed_contents(contents, input_type="document")
        record = {
            "id": asset_id,
            "source": source or filename or asset_id,
            "filename": filename,
            "mime_type": mime_type or mimetypes.guess_type(filename)[0],
            "image_path": str(image_path.relative_to(self.project_root)),
            "metadata": metadata or {},
            "created_at": datetime.now(timezone.utc).isoformat(),
            "provider": self.settings.visual_embedding_provider,
            "model": self.settings.visual_embedding_model,
            "late_interaction_grid": self.settings.visual_late_interaction_grid,
            "vector_count": len(vectors),
            "vector_roles": roles,
            "embedding_dim": len(vectors[0]) if vectors else 0,
            "vectors": vectors,
        }

        records = self._load_index(silent=True)
        records[asset_id] = record
        self._write_index(records)
        return {
            "status": "indexed",
            "asset_id": asset_id,
            "source": record["source"],
            "vector_count": len(vectors),
            "warnings": [],
        }

    def search(
        self,
        *,
        image_bytes: bytes | None = None,
        text: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        if not self.settings.visual_search_enabled:
            return []
        if not image_bytes and not (text or "").strip():
            return []
        self._ensure_ready()

        records = self._load_index(silent=True)
        if not records:
            return []

        query_contents: list[list[dict[str, str]]] = []
        if image_bytes:
            data_urls, _roles = self._image_data_urls(self._open_image(image_bytes))
            query_contents.extend(
                self._multimodal_content(image_data_url=data_url, text=text if index == 0 else None)
                for index, data_url in enumerate(data_urls)
            )
        elif (text or "").strip():
            query_contents.append(self._multimodal_content(text=text))

        query_vectors = self._vectors_array(self._embed_contents(query_contents, input_type="query"))
        if query_vectors is None:
            return []

        top_k = limit or self.settings.visual_top_k
        results: list[dict[str, Any]] = []
        for record in records.values():
            asset_vectors = self._vectors_array(record.get("vectors") or [])
            if asset_vectors is None:
                continue

            similarities = query_vectors @ asset_vectors.T
            max_per_query = similarities.max(axis=1)
            mean_score = float(max_per_query.mean())
            max_score = float(similarities.max())
            score = 0.7 * mean_score + 0.3 * max_score
            if score < self.settings.visual_min_score:
                continue

            item = self._public_asset(record)
            item.update(
                {
                    "score": round(score, 4),
                    "max_score": round(max_score, 4),
                    "mean_score": round(mean_score, 4),
                    "match_type": "image_text" if image_bytes and (text or "").strip() else ("image" if image_bytes else "text"),
                }
            )
            results.append(item)

        results.sort(key=lambda item: item["score"], reverse=True)
        return results[:top_k]

    def prompt_context(self, results: list[dict[str, Any]]) -> str:
        if not results:
            return ""
        lines = [
            "Native image-vector search matches "
            f"({self.settings.visual_embedding_provider}/{self.settings.visual_embedding_model}, tiled late interaction):"
        ]
        for index, item in enumerate(results, start=1):
            metadata = item.get("metadata") or {}
            metadata_text = "; ".join(f"{key}={value}" for key, value in metadata.items() if value)
            suffix = f" | metadata: {metadata_text}" if metadata_text else ""
            lines.append(
                f"[{index}] source={item.get('source')} score={item.get('score')} "
                f"match_type={item.get('match_type')}{suffix}"
            )
        return "\n".join(lines)

    def _ensure_ready(self) -> None:
        if not self.settings.visual_search_enabled:
            raise ServiceConfigurationError("Visual image-vector search is disabled.")
        missing_dependencies = self._missing_dependencies()
        if missing_dependencies:
            raise ServiceConfigurationError(
                "Visual image-vector search requires dependencies: " + ", ".join(missing_dependencies)
            )
        missing_api_config = self._missing_api_config()
        if missing_api_config:
            raise ServiceConfigurationError(
                "Visual image-vector search requires API configuration: " + ", ".join(missing_api_config)
            )

    def _missing_dependencies(self) -> list[str]:
        missing = []
        if np is None:
            missing.append("numpy")
        if Image is None or ImageOps is None:
            missing.append("pillow")
        return missing

    def _missing_api_config(self) -> list[str]:
        provider = self.settings.visual_embedding_provider.lower().strip()
        if provider != "voyage":
            return [f"unsupported_VISUAL_EMBEDDING_PROVIDER:{provider}"]
        if not self.settings.voyage_api_key:
            return ["VOYAGE_API_KEY"]
        if not self.settings.visual_embedding_model:
            return ["VISUAL_EMBEDDING_MODEL"]
        return []

    def _embed_contents(self, contents: list[list[dict[str, str]]], *, input_type: str) -> list[list[float]]:
        provider = self.settings.visual_embedding_provider.lower().strip()
        if provider != "voyage":
            raise ServiceConfigurationError(f"Unsupported VISUAL_EMBEDDING_PROVIDER: {provider}")
        if not contents:
            return []
        payload = {
            "inputs": [{"content": content} for content in contents],
            "model": self.settings.visual_embedding_model,
            "input_type": input_type,
            "truncation": True,
        }
        try:
            response = httpx.post(
                VOYAGE_MULTIMODAL_ENDPOINT,
                headers={
                    "Authorization": f"Bearer {self.settings.voyage_api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=self.settings.visual_embedding_timeout_seconds,
            )
            response.raise_for_status()
            vectors = self._vectors_from_response(response.json())
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:500] if exc.response is not None else str(exc)
            raise ServiceConfigurationError(f"Voyage multimodal embedding API error: {detail}") from exc
        except Exception as exc:
            raise ServiceConfigurationError(f"Voyage multimodal embedding request failed: {type(exc).__name__}") from exc

        if len(vectors) != len(contents):
            raise ServiceConfigurationError(
                f"Voyage multimodal embedding returned {len(vectors)} vectors for {len(contents)} inputs."
            )
        return vectors

    def _vectors_from_response(self, data: dict[str, Any]) -> list[list[float]]:
        if isinstance(data.get("embeddings"), list):
            return data["embeddings"]
        if isinstance(data.get("data"), list):
            vectors = []
            for item in data["data"]:
                if isinstance(item, dict) and isinstance(item.get("embedding"), list):
                    vectors.append(item["embedding"])
            if vectors:
                return vectors
        raise ServiceConfigurationError("Voyage multimodal embedding response did not contain embeddings.")

    def _open_image(self, image_bytes: bytes):
        if not image_bytes:
            raise ServiceConfigurationError("Uploaded image is empty.")
        image = Image.open(BytesIO(image_bytes))
        image = ImageOps.exif_transpose(image)
        return image.convert("RGB")

    def _image_data_urls(self, image) -> tuple[list[str], list[str]]:
        images = [image.copy()]
        roles = ["full"]
        grid = max(int(self.settings.visual_late_interaction_grid), 1)
        if grid > 1:
            width, height = image.size
            if width >= grid * 16 and height >= grid * 16:
                tile_width = width // grid
                tile_height = height // grid
                for row in range(grid):
                    for col in range(grid):
                        left = col * tile_width
                        upper = row * tile_height
                        right = width if col == grid - 1 else (col + 1) * tile_width
                        lower = height if row == grid - 1 else (row + 1) * tile_height
                        if right - left >= 16 and lower - upper >= 16:
                            images.append(image.crop((left, upper, right, lower)))
                            roles.append(f"tile_{row}_{col}")
        return [self._image_to_data_url(item) for item in images], roles

    def _image_to_data_url(self, image) -> str:
        output = BytesIO()
        image.save(output, format="PNG")
        encoded = base64.b64encode(output.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"

    def _multimodal_content(self, *, image_data_url: str | None = None, text: str | None = None) -> list[dict[str, str]]:
        content: list[dict[str, str]] = []
        if (text or "").strip():
            content.append({"type": "text", "text": text.strip()})
        if image_data_url:
            content.append({"type": "image_base64", "image_base64": image_data_url})
        return content

    def _vectors_array(self, vectors: list[list[float]]):
        if not vectors:
            return None
        array = np.asarray(vectors, dtype=np.float32)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        norms = np.linalg.norm(array, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return array / norms

    def _load_index(self, *, silent: bool = False) -> dict[str, Any]:
        if not self.index_path.exists():
            return {}
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
        except Exception:
            if silent:
                return {}
            raise
        return data.get("assets", {})

    def _write_index(self, records: dict[str, Any]) -> None:
        self.index_root.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "api_multimodal_late_interaction_v1",
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "provider": self.settings.visual_embedding_provider,
            "model": self.settings.visual_embedding_model,
            "assets": records,
        }
        self.index_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _public_asset(self, record: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": record["id"],
            "source": record.get("source") or record.get("filename") or record["id"],
            "mime_type": record.get("mime_type"),
            "metadata": record.get("metadata") or {},
            "vector_count": int(record.get("vector_count") or len(record.get("vectors") or [])),
            "created_at": record.get("created_at"),
        }

    def _asset_text(self, *, source: str | None, filename: str, metadata: dict[str, Any]) -> str:
        parts = [f"source: {source or filename}"]
        for key, value in metadata.items():
            if value is not None:
                parts.append(f"{key}: {value}")
        return "\n".join(parts)

    def _asset_id(self, image_bytes: bytes, filename: str) -> str:
        digest = hashlib.sha256(image_bytes + filename.encode("utf-8", errors="ignore")).hexdigest()[:20]
        return f"visual-{digest}"

    def _extension(self, filename: str, mime_type: str | None) -> str:
        guessed = mimetypes.guess_extension(mime_type or "") if mime_type else None
        suffix = Path(filename or "").suffix.lower()
        return suffix if suffix in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"} else (guessed or ".png")
