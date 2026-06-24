from app.config import get_settings
from app.schemas import ChatResponse, MultimodalChatRequest
from app.services.provider_clients import ProviderClients
from app.services.runtime_services import conversation_store


class MultimodalService:
    def __init__(self, agent):
        self.agent = agent
        self.settings = get_settings()
        self.provider_clients = ProviderClients()

    async def answer(self, request: MultimodalChatRequest) -> ChatResponse:
        query = request.message
        trace = {}
        if request.image_base64:
            observation = await self.provider_clients.describe_medical_image(
                image_base64=request.image_base64,
                image_mime_type=request.image_mime_type or "image/png",
                user_question=request.message,
            )
            query = (
                f"{request.message}\n\n"
                "Quan sát an toàn từ mô hình thị giác y tế/API:\n"
                f"{observation}\n\n"
                "Hãy dùng các quan sát này như dữ liệu đầu vào, sau đó truy xuất nguồn y tế liên quan "
                "và trả lời có trích dẫn. Không chẩn đoán chắc chắn chỉ từ ảnh."
            )
            trace["has_image"] = True
            trace["image_mime_type"] = request.image_mime_type
            trace["vision_provider"] = self.settings.vision_provider
            trace["vision_model"] = self.settings.vision_model
            trace["vision_observation"] = observation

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
