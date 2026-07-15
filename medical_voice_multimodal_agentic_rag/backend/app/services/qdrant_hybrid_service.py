from pathlib import Path
from typing import Any

from app.config import get_settings
from app.services.service_errors import ServiceConfigurationError

try:
    from langchain_core.documents import Document
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_openai import AzureOpenAIEmbeddings, OpenAIEmbeddings
    from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
    from qdrant_client import QdrantClient
    from qdrant_client.http import models as qmodels
except Exception:  # pragma: no cover - optional production dependency path
    Document = None
    HuggingFaceEmbeddings = None
    OpenAIEmbeddings = None
    AzureOpenAIEmbeddings = None
    FastEmbedSparse = None
    QdrantVectorStore = None
    RetrievalMode = None
    QdrantClient = None
    qmodels = None

try:
    from langchain_cohere import CohereEmbeddings
except Exception:  # pragma: no cover - optional provider dependency
    CohereEmbeddings = None

try:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
except Exception:  # pragma: no cover - optional provider dependency
    GoogleGenerativeAIEmbeddings = None

try:
    from langchain_mistralai import MistralAIEmbeddings
except Exception:  # pragma: no cover - optional provider dependency
    MistralAIEmbeddings = None

try:
    from langchain_voyageai import VoyageAIEmbeddings
except Exception:  # pragma: no cover - optional provider dependency
    VoyageAIEmbeddings = None


class QdrantHybridService:
    def __init__(self, project_root: Path | None = None):
        self.settings = get_settings()
        self.project_root = project_root or Path(__file__).resolve().parents[3]
        self._client = None
        self._dense_embeddings = None
        self._sparse_embeddings = None
        self._vector_store = None

    def available(self) -> bool:
        return all(
            item is not None
            for item in [Document, FastEmbedSparse, QdrantVectorStore, RetrievalMode, QdrantClient, qmodels]
        )

    def mode(self) -> str:
        if self.settings.qdrant_url:
            return "qdrant_cloud"
        return "missing_qdrant_cloud_config"

    def index_children(self, child_chunks: list[dict[str, Any]], force_recreate: bool = True) -> dict[str, Any]:
        if not self.available():
            return {"qdrant_status": "disabled_missing_qdrant_dependencies"}
        validation_error = self._validate_api_service_config()
        if validation_error:
            return {"qdrant_status": validation_error, "qdrant_mode": self.mode()}
        if not child_chunks:
            return {"qdrant_status": "no_child_chunks"}

        try:
            client = self._get_client()
            collection_name = self.settings.qdrant_collection
            dense_size = len(self._get_dense_embeddings().embed_query("dimension probe"))
            if force_recreate and client.collection_exists(collection_name):
                client.delete_collection(collection_name)
            if not client.collection_exists(collection_name):
                client.create_collection(
                    collection_name=collection_name,
                    vectors_config=qmodels.VectorParams(size=dense_size, distance=qmodels.Distance.COSINE),
                    sparse_vectors_config={self.settings.sparse_vector_name: qmodels.SparseVectorParams()},
                )

            vector_store = self._get_vector_store()
            documents = [
                Document(
                    page_content=child["content"],
                    metadata={
                        "child_id": child["id"],
                        "parent_id": child["parent_id"],
                        "document_id": child["document_id"],
                        "source": child["source"],
                        "source_type": child["source_type"],
                        "section": child["section"],
                        "page": child.get("page"),
                        "section_type": child.get("section_type"),
                        "clinical_tags": child.get("clinical_tags", []),
                        "has_table": child.get("has_table", False),
                        "has_dosage": child.get("has_dosage", False),
                        "chunk_role": child.get("chunk_role"),
                        "snippet": child["snippet"],
                    },
                )
                for child in child_chunks
            ]
            vector_store.add_documents(documents)
            return {
                "qdrant_status": "ready",
                "qdrant_mode": self.mode(),
                "qdrant_collection": collection_name,
                "qdrant_child_count": len(child_chunks),
                "embedding_provider": self._embedding_provider(),
            }
        except (ImportError, RuntimeError) as exc:
            return {"qdrant_status": f"index_failed:{type(exc).__name__}:{exc}"}
        except Exception as exc:
            return {"qdrant_status": f"index_failed:{type(exc).__name__}:{exc}"}

    def search(self, query: str, source_filter: str | None = None, limit: int = 5) -> list[dict[str, Any]]:
        if not self.available():
            raise ServiceConfigurationError("Qdrant hybrid retrieval dependencies are not installed.")
        validation_error = self._validate_api_service_config()
        if validation_error:
            raise ServiceConfigurationError(validation_error)
        try:
            vector_store = self._get_vector_store()
            docs = vector_store.similarity_search(query, k=limit * 4)
        except Exception as exc:
            raise ServiceConfigurationError(f"Qdrant hybrid retrieval request failed: {type(exc).__name__}") from exc

        results: list[dict[str, Any]] = []
        for rank, doc in enumerate(docs, start=1):
            metadata = doc.metadata or {}
            source = metadata.get("source", "")
            if source_filter and source_filter.lower() not in source.lower():
                continue
            results.append(
                {
                    "id": metadata.get("child_id"),
                    "parent_id": metadata.get("parent_id"),
                    "child_id": metadata.get("child_id"),
                    "source": source,
                    "source_type": metadata.get("source_type", "unknown"),
                    "section": metadata.get("section"),
                    "page": metadata.get("page"),
                    "section_type": metadata.get("section_type"),
                    "clinical_tags": metadata.get("clinical_tags", []),
                    "has_table": metadata.get("has_table", False),
                    "has_dosage": metadata.get("has_dosage", False),
                    "chunk_role": metadata.get("chunk_role"),
                    "snippet": metadata.get("snippet") or doc.page_content[:420],
                    "content": doc.page_content,
                    "citation": {
                        "source": source,
                        "section": metadata.get("section"),
                        "page": metadata.get("page"),
                        "source_type": metadata.get("source_type", "unknown"),
                        "snippet": metadata.get("snippet") or doc.page_content[:420],
                    },
                    "score": round(1.0 / rank, 4),
                    "retrieval_backend": "qdrant_hybrid_dense_sparse",
                    "qdrant_mode": self.mode(),
                }
            )
            if len(results) >= limit:
                break
        return results

    def list_documents(self, scan_limit: int = 20000) -> list[dict[str, Any]]:
        """List distinct source documents currently stored in the Qdrant collection.

        Reads directly from Qdrant so the document list survives ephemeral
        filesystems (e.g. Railway) where no local index file is persisted.
        Returns an empty list on any failure instead of raising.
        """
        if not self.available() or self._validate_api_service_config():
            return []
        try:
            client = self._get_client()
            collection_name = self.settings.qdrant_collection
            if not client.collection_exists(collection_name):
                return []
            documents: dict[str, dict[str, Any]] = {}
            next_offset = None
            scanned = 0
            while scanned < scan_limit:
                points, next_offset = client.scroll(
                    collection_name=collection_name,
                    with_payload=True,
                    with_vectors=False,
                    limit=256,
                    offset=next_offset,
                )
                if not points:
                    break
                for point in points:
                    payload = point.payload or {}
                    metadata = payload.get("metadata", payload)
                    source = metadata.get("source") or "unknown"
                    document_id = str(metadata.get("document_id") or source)
                    if document_id not in documents:
                        documents[document_id] = {
                            "id": document_id,
                            "source": source,
                            "source_type": metadata.get("source_type", "unknown"),
                        }
                scanned += len(points)
                if next_offset is None:
                    break
            return list(documents.values())
        except Exception:
            return []

    def _get_client(self):
        if self._client is not None:
            return self._client
        if self.settings.qdrant_url:
            self._client = QdrantClient(
                url=self.settings.qdrant_url,
                api_key=self.settings.qdrant_api_key or None,
            )
        else:
            raise RuntimeError("QDRANT_URL is required for managed Qdrant retrieval.")
        return self._client

    def _get_vector_store(self):
        if self._vector_store is None:
            self._vector_store = QdrantVectorStore(
                client=self._get_client(),
                collection_name=self.settings.qdrant_collection,
                embedding=self._get_dense_embeddings(),
                sparse_embedding=self._get_sparse_embeddings(),
                retrieval_mode=RetrievalMode.HYBRID,
                sparse_vector_name=self.settings.sparse_vector_name,
            )
        return self._vector_store

    def _get_dense_embeddings(self):
        if self._dense_embeddings is not None:
            return self._dense_embeddings
        provider = self._embedding_provider()
        if provider == "openai":
            if not self.settings.openai_api_key:
                raise RuntimeError("OPENAI_API_KEY is required for OpenAI embeddings")
            self._dense_embeddings = OpenAIEmbeddings(
                model=self.settings.openai_embedding_model,
                api_key=self.settings.openai_api_key,
            )
        elif provider == "azure_openai":
            if AzureOpenAIEmbeddings is None:
                raise RuntimeError("langchain-openai with AzureOpenAIEmbeddings is required for Azure embeddings")
            if not all(
                [
                    self.settings.azure_openai_endpoint,
                    self.settings.azure_openai_api_key,
                    self.settings.azure_openai_embedding_deployment,
                ]
            ):
                raise RuntimeError("AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY and AZURE_OPENAI_EMBEDDING_DEPLOYMENT are required")
            self._dense_embeddings = AzureOpenAIEmbeddings(
                azure_deployment=self.settings.azure_openai_embedding_deployment,
                azure_endpoint=self.settings.azure_openai_endpoint,
                api_key=self.settings.azure_openai_api_key,
                api_version=self.settings.azure_openai_api_version,
            )
        elif provider == "cohere":
            if CohereEmbeddings is None:
                raise RuntimeError("langchain-cohere is required for Cohere embeddings")
            if not self.settings.cohere_api_key:
                raise RuntimeError("COHERE_API_KEY is required for Cohere embeddings")
            self._dense_embeddings = CohereEmbeddings(
                model=self.settings.cohere_embedding_model,
                cohere_api_key=self.settings.cohere_api_key,
            )
        elif provider == "voyage":
            if VoyageAIEmbeddings is None:
                raise RuntimeError("langchain-voyageai is required for Voyage embeddings")
            if not self.settings.voyage_api_key:
                raise RuntimeError("VOYAGE_API_KEY is required for Voyage embeddings")
            self._dense_embeddings = VoyageAIEmbeddings(
                model=self.settings.voyage_embedding_model,
                voyage_api_key=self.settings.voyage_api_key,
            )
        elif provider == "google":
            if GoogleGenerativeAIEmbeddings is None:
                raise RuntimeError("langchain-google-genai is required for Google embeddings")
            if not self.settings.gemini_api_key:
                raise RuntimeError("GEMINI_API_KEY is required for Google embeddings")
            self._dense_embeddings = GoogleGenerativeAIEmbeddings(
                model=self.settings.google_embedding_model,
                google_api_key=self.settings.gemini_api_key,
            )
        elif provider == "mistral":
            if MistralAIEmbeddings is None:
                raise RuntimeError("langchain-mistralai is required for Mistral embeddings")
            if not self.settings.mistral_api_key:
                raise RuntimeError("MISTRAL_API_KEY is required for Mistral embeddings")
            self._dense_embeddings = MistralAIEmbeddings(
                model=self.settings.mistral_embedding_model,
                api_key=self.settings.mistral_api_key,
            )
        else:
            raise RuntimeError(f"Unsupported API embedding provider: {provider}")
        return self._dense_embeddings

    def _get_sparse_embeddings(self):
        if self._sparse_embeddings is None:
            self._sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")
        return self._sparse_embeddings

    def _embedding_provider(self) -> str:
        provider = self.settings.embedding_provider.lower()
        if provider == "auto":
            return "openai"
        return provider

    def _validate_api_service_config(self) -> str | None:
        missing: list[str] = []
        if not self.settings.qdrant_url:
            missing.append("QDRANT_URL")
        if not self.settings.qdrant_api_key:
            missing.append("QDRANT_API_KEY")
        provider = self._embedding_provider()
        if provider == "openai" and not self.settings.openai_api_key:
            missing.append("OPENAI_API_KEY")
        elif provider == "azure_openai":
            if not self.settings.azure_openai_endpoint:
                missing.append("AZURE_OPENAI_ENDPOINT")
            if not self.settings.azure_openai_api_key:
                missing.append("AZURE_OPENAI_API_KEY")
            if not self.settings.azure_openai_embedding_deployment:
                missing.append("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
        elif provider == "cohere" and not self.settings.cohere_api_key:
            missing.append("COHERE_API_KEY")
        elif provider == "voyage" and not self.settings.voyage_api_key:
            missing.append("VOYAGE_API_KEY")
        elif provider == "google" and not self.settings.gemini_api_key:
            missing.append("GEMINI_API_KEY")
        elif provider == "mistral" and not self.settings.mistral_api_key:
            missing.append("MISTRAL_API_KEY")
        elif provider not in {"openai", "azure_openai", "cohere", "voyage", "google", "mistral"}:
            missing.append(f"UNSUPPORTED_API_EMBEDDING_PROVIDER:{provider}")
        if missing:
            return f"missing_api_service_config:{','.join(missing)}"
        return None
