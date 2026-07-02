import base64

from app.config import get_settings
from app.schemas import ChatResponse, MultimodalChatRequest
from app.services.provider_clients import ProviderClients
from app.services.runtime_services import conversation_store
from app.services.service_errors import ServiceConfigurationError
from app.services.visual_search_service import VisualSearchService


class MultimodalService:
    def __init__(self, agent, visual_search_service: VisualSearchService | None = None):
        self.agent = agent
        self.settings = get_settings()
        self.provider_clients = ProviderClients()
        self.visual_search_service = visual_search_service or VisualSearchService()

    async def answer(self, request: MultimodalChatRequest) -> ChatResponse:
        query = request.message
        trace = {}
        if request.image_base64:
            image_bytes = base64.b64decode(request.image_base64)
            visual_results = []
            try:
                visual_results = self.visual_search_service.search(
                    image_bytes=image_bytes,
                    text=request.message,
                    limit=self.settings.visual_top_k,
                )
            except ServiceConfigurationError:
                raise
            except Exception as exc:
                trace["visual_search_error"] = f"{type(exc).__name__}: {exc}"

            observation = await self.provider_clients.describe_medical_image(
                image_base64=request.image_base64,
                image_mime_type=request.image_mime_type or "image/png",
                user_question=request.message,
            )
            visual_context = self.visual_search_service.prompt_context(visual_results)
            query = (
                f"{request.message}\n\n"
                "Safe observations from the medical vision model/API:\n"
                f"{observation}\n\n"
                f"{visual_context}\n\n"
                "Use the visual observations and native image-vector matches only as input context, "
                "then retrieve medical sources and answer with citations. Do not make a definitive "
                "diagnosis from the image alone."
            )
            trace["has_image"] = True
            trace["image_mime_type"] = request.image_mime_type
            trace["vision_provider"] = self.settings.vision_provider
            trace["vision_model"] = self.settings.vision_model
            trace["vision_observation"] = observation
            trace["visual_search"] = {
                "enabled": self.settings.visual_search_enabled,
                "result_count": len(visual_results),
                "results": visual_results,
                "diagnostics": self.visual_search_service.diagnostics(),
            }

        result = await self.agent.ainvoke(
            {
                "query": query,
                "conversation_id": request.conversation_id,
                "source_filter": request.source_filter,
                "user_role": request.user_role,
                "locale": request.locale,
                "trace": trace,
                "conversation_summary": conversation_store.get_summary(request.conversation_id),
                "chat_history": conversation_store.get_last_turn(request.conversation_id),
            }
        )
        response = ChatResponse(**result)
        conversation_store.save(
            request.conversation_id,
            result.get("conversation_summary", ""),
            request.message,
            response.answer,
        )
        return response
