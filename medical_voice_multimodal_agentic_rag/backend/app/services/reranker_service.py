import json
from typing import Any

import httpx
from openai import OpenAI

from app.config import get_settings
from app.services.service_errors import ServiceConfigurationError


class NeuralRerankerService:
    """Second-stage neural reranking for product retrieval quality.

    Provider order in auto mode:
    1. Cohere Rerank when COHERE_API_KEY is configured.
    2. Voyage rerank when VOYAGE_API_KEY is configured.
    3. OpenAI LLM reranker when OPENAI_API_KEY is configured.
    4. Local BGE is allowed only when REQUIRE_API_SERVICES=false.
    """

    def __init__(self):
        self.settings = get_settings()
        self._local_reranker = None
        self._local_backend = ""

    def diagnostics(self) -> dict[str, Any]:
        provider = self._active_provider()
        return {
            "enabled": self.settings.neural_reranking_enabled,
            "provider": provider,
            "configured": provider != "none",
            "model": self._model_for_provider(provider),
            "max_candidates": self.settings.reranker_max_candidates,
            "weight": self.settings.reranker_weight,
        }

    def rerank(self, query: str, candidates: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
        if not self.settings.neural_reranking_enabled or len(candidates) < 2:
            return candidates

        provider = self._active_provider()
        if provider == "none":
            if self.settings.require_api_services:
                raise ServiceConfigurationError("API reranker is required when REQUIRE_API_SERVICES=true.")
            return candidates

        pool_size = min(len(candidates), max(limit, self.settings.reranker_max_candidates))
        pool = candidates[:pool_size]
        tail = candidates[pool_size:]
        documents = [self._document_text(candidate) for candidate in pool]
        top_n = min(pool_size, max(limit, pool_size))

        try:
            if provider == "cohere":
                scores = self._rerank_with_cohere(query, documents, top_n)
            elif provider == "voyage":
                scores = self._rerank_with_voyage(query, documents, top_n)
            elif provider == "openai_llm":
                scores = self._rerank_with_openai(query, documents[: min(len(documents), 12)])
            elif provider == "local_bge":
                scores = self._rerank_with_local_bge(query, documents)
            else:
                return candidates
        except Exception as exc:
            if self.settings.require_api_services:
                raise ServiceConfigurationError(f"API reranker request failed: {type(exc).__name__}") from exc
            fallback = [dict(candidate) for candidate in candidates]
            for item in fallback[:limit]:
                item["reranker_provider"] = provider
                item["reranker_status"] = f"fallback:{type(exc).__name__}"
            return fallback

        reranked_pool = self._merge_scores(pool, scores, provider)
        return reranked_pool + tail

    def _active_provider(self) -> str:
        provider = self.settings.reranker_provider.lower().strip()
        if provider in {"none", "off", "disabled"}:
            return "none"
        if provider == "auto":
            if self.settings.cohere_api_key:
                return "cohere"
            if self.settings.voyage_api_key:
                return "voyage"
            if self.settings.openai_api_key:
                return "openai_llm"
            if not self.settings.require_api_services and self.settings.local_reranker_enabled:
                return "local_bge"
            return "none"
        if provider == "cohere" and self.settings.cohere_api_key:
            return "cohere"
        if provider == "voyage" and self.settings.voyage_api_key:
            return "voyage"
        if provider in {"openai", "openai_llm", "llm"} and self.settings.openai_api_key:
            return "openai_llm"
        if provider in {"local", "local_bge", "bge"} and not self.settings.require_api_services and self.settings.local_reranker_enabled:
            return "local_bge"
        return "none"

    def _model_for_provider(self, provider: str) -> str:
        if provider == "cohere":
            return self.settings.reranker_model
        if provider == "voyage":
            return self.settings.voyage_rerank_model
        if provider == "openai_llm":
            return self.settings.openai_rerank_model
        if provider == "local_bge":
            return self.settings.local_reranker_model
        return ""

    def _rerank_with_cohere(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        response = httpx.post(
            "https://api.cohere.com/v2/rerank",
            headers={
                "Authorization": f"Bearer {self.settings.cohere_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.settings.reranker_model,
                "query": query,
                "documents": documents,
                "top_n": top_n,
            },
            timeout=self.settings.reranker_timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        return [
            (int(item["index"]), float(item["relevance_score"]))
            for item in payload.get("results", [])
            if "index" in item and "relevance_score" in item
        ]

    def _rerank_with_voyage(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        response = httpx.post(
            "https://api.voyageai.com/v1/rerank",
            headers={
                "Authorization": f"Bearer {self.settings.voyage_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.settings.voyage_rerank_model,
                "query": query,
                "documents": documents,
                "top_k": top_n,
                "truncation": True,
            },
            timeout=self.settings.reranker_timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        return [
            (int(item["index"]), float(item["relevance_score"]))
            for item in payload.get("results", [])
            if "index" in item and "relevance_score" in item
        ]

    def _rerank_with_openai(self, query: str, documents: list[str]) -> list[tuple[int, float]]:
        kwargs: dict[str, Any] = {"api_key": self.settings.openai_api_key}
        if self.settings.openai_base_url:
            kwargs["base_url"] = self.settings.openai_base_url
        client = OpenAI(**kwargs)
        candidate_block = "\n\n".join(
            f"[{index}]\n{document}"
            for index, document in enumerate(documents)
        )
        response = client.chat.completions.create(
            model=self.settings.openai_rerank_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a clinical RAG reranker. Rank candidate snippets for usefulness in answering the query. "
                        "Prioritize exact clinical relevance, medication/dosage/lab/safety terms, guideline-like evidence, and source specificity. "
                        "Return only valid JSON: {\"ranked\":[{\"index\":0,\"score\":0.0}]}. Scores must be between 0 and 1."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Query:\n{query}\n\nCandidates:\n{candidate_block}",
                },
            ],
            **self._openai_temperature_param(self.settings.openai_rerank_model),
            **self._openai_completion_limit_param(self.settings.openai_rerank_model, 1200),
        )
        raw = response.choices[0].message.content or "{}"
        payload = json.loads(self._extract_json(raw))
        ranked = payload.get("ranked", [])
        return [
            (int(item["index"]), float(item["score"]))
            for item in ranked
            if isinstance(item, dict) and "index" in item and "score" in item
        ]

    def _rerank_with_local_bge(self, query: str, documents: list[str]) -> list[tuple[int, float]]:
        reranker = self._get_local_reranker()
        pairs = [[query, document] for document in documents]
        if self._local_backend == "flag_embedding":
            scores = reranker.compute_score(pairs, normalize=True)
        else:
            scores = reranker.predict(pairs)
        if not isinstance(scores, list):
            scores = list(scores)
        normalized = self._normalize_scores([float(score) for score in scores])
        return list(enumerate(normalized))

    def _get_local_reranker(self):
        if self._local_reranker is not None:
            return self._local_reranker
        try:
            from FlagEmbedding import FlagReranker

            self._local_backend = "flag_embedding"
            self._local_reranker = FlagReranker(self.settings.local_reranker_model, use_fp16=False)
            return self._local_reranker
        except Exception:
            from sentence_transformers import CrossEncoder

            self._local_backend = "sentence_transformers"
            self._local_reranker = CrossEncoder(self.settings.local_reranker_model)
            return self._local_reranker

    def _merge_scores(
        self,
        candidates: list[dict[str, Any]],
        neural_scores: list[tuple[int, float]],
        provider: str,
    ) -> list[dict[str, Any]]:
        if not neural_scores:
            return candidates

        score_by_index = {index: score for index, score in neural_scores}
        normalized_scores = self._normalize_scores(list(score_by_index.values()))
        for key, score in zip(score_by_index.keys(), normalized_scores):
            score_by_index[key] = score

        weight = min(max(self.settings.reranker_weight, 0.0), 1.0)
        reranked: list[dict[str, Any]] = []
        for index, candidate in enumerate(candidates):
            item = dict(candidate)
            neural_score = score_by_index.get(index)
            if neural_score is None:
                neural_score = 0.0
            base_score = float(item.get("rerank_score", item.get("score", 0)) or 0)
            item["neural_rerank_score"] = round(neural_score, 4)
            item["reranker_provider"] = provider
            item["reranker_model"] = self._model_for_provider(provider)
            item["reranker_status"] = "ready"
            item["rerank_score"] = round(weight * neural_score + (1 - weight) * base_score, 4)
            item["rerank_strategy"] = f"{provider}_neural_plus_medical_mmr"
            reranked.append(item)

        reranked.sort(key=lambda item: item["rerank_score"], reverse=True)
        return reranked

    def _normalize_scores(self, scores: list[float]) -> list[float]:
        if not scores:
            return []
        min_score = min(scores)
        max_score = max(scores)
        if max_score == min_score:
            return [1.0 for _ in scores]
        return [(score - min_score) / (max_score - min_score) for score in scores]

    def _extract_json(self, text: str) -> str:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return text[start : end + 1]
        return text

    def _openai_completion_limit_param(self, model: str, max_tokens: int) -> dict[str, int]:
        normalized = model.lower()
        if normalized.startswith("gpt-5") or normalized.startswith("o"):
            return {"max_completion_tokens": max_tokens}
        return {"max_tokens": max_tokens}

    def _openai_temperature_param(self, model: str, temperature: float = 0) -> dict[str, float]:
        # gpt-5.x and o-series reasoning models only support the default temperature (1).
        normalized = model.lower()
        if normalized.startswith("gpt-5") or normalized.startswith("o"):
            return {}
        return {"temperature": temperature}

    def _document_text(self, candidate: dict[str, Any]) -> str:
        parts = [
            f"source: {candidate.get('source', '')}",
            f"source_type: {candidate.get('source_type', '')}",
            f"section: {candidate.get('section', '')}",
            f"page: {candidate.get('page', '')}",
            f"section_type: {candidate.get('section_type', '')}",
            f"clinical_tags: {', '.join(candidate.get('clinical_tags') or [])}",
            f"snippet: {candidate.get('snippet', '')}",
            f"content: {candidate.get('content', '')}",
        ]
        text = "\n".join(part for part in parts if not part.endswith(": "))
        return text[: self.settings.reranker_max_document_chars]
