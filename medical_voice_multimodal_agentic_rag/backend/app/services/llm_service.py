from typing import Any

from app.config import get_settings

try:
    from langchain_anthropic import ChatAnthropic
except Exception:  # pragma: no cover - optional provider dependency
    ChatAnthropic = None

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
except Exception:  # pragma: no cover - optional provider dependency
    ChatGoogleGenerativeAI = None

try:
    from langchain_mistralai import ChatMistralAI
except Exception:  # pragma: no cover - optional provider dependency
    ChatMistralAI = None

try:
    from langchain_openai import AzureChatOpenAI, ChatOpenAI
except Exception:  # pragma: no cover - required base dependency in production
    AzureChatOpenAI = None
    ChatOpenAI = None


def extract_message_text(message: Any) -> str:
    """Return text from both legacy messages and Responses API content blocks."""
    text = getattr(message, "text", None)
    if callable(text):
        try:
            text = text()
        except TypeError:
            text = None
    if isinstance(text, str):
        return text

    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "" if content is None else str(content)

    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
            continue
        if isinstance(block, dict):
            block_text = block.get("text")
        else:
            block_text = getattr(block, "text", None)
        if isinstance(block_text, str):
            parts.append(block_text)
    return "\n".join(parts)


class LLMService:
    def __init__(self):
        self.settings = get_settings()

    def is_configured(self) -> bool:
        provider = self.settings.llm_provider.lower()
        if provider == "openai":
            return bool(self.settings.openai_api_key and ChatOpenAI)
        if provider == "azure_openai":
            return bool(
                self.settings.azure_openai_endpoint
                and self.settings.azure_openai_api_key
                and self.settings.azure_openai_chat_deployment
                and AzureChatOpenAI
            )
        if provider == "anthropic":
            return bool(self.settings.anthropic_api_key and ChatAnthropic)
        if provider == "gemini":
            return bool(self.settings.gemini_api_key and ChatGoogleGenerativeAI)
        if provider == "mistral":
            return bool(self.settings.mistral_api_key and ChatMistralAI)
        return False

    def get_chat_model(self, temperature: float = 0.0):
        provider = self.settings.llm_provider.lower()
        if provider == "openai":
            if not self.settings.openai_api_key or ChatOpenAI is None:
                return None
            is_reasoning_model = self.settings.chat_model.lower().startswith(("gpt-5", "o"))
            reasoning_effort = (
                (self.settings.openai_reasoning_effort.strip() or None) if is_reasoning_model else None
            )
            return ChatOpenAI(
                model=self.settings.chat_model,
                api_key=self.settings.openai_api_key,
                base_url=self.settings.openai_base_url or None,
                # GPT-5.5 rejects reasoning_effort together with function tools
                # on /v1/chat/completions. The Responses API supports both and
                # LangChain translates reasoning_effort to reasoning.effort.
                use_responses_api=True,
                # Use LangChain's normalized Responses API content blocks. All
                # consumers extract text through extract_message_text().
                output_version="responses/v1",
                # gpt-5.x / o-series reasoning models reject a non-default
                # temperature, so omit it entirely for them regardless of
                # whether reasoning_effort is set. This keeps the call valid
                # even when OPENAI_REASONING_EFFORT is turned off.
                temperature=None if is_reasoning_model else temperature,
                reasoning_effort=reasoning_effort,
            )
        if provider == "azure_openai":
            if not self.is_configured():
                return None
            return AzureChatOpenAI(
                azure_deployment=self.settings.azure_openai_chat_deployment,
                azure_endpoint=self.settings.azure_openai_endpoint,
                api_key=self.settings.azure_openai_api_key,
                api_version=self.settings.azure_openai_api_version,
                temperature=temperature,
            )
        if provider == "anthropic":
            if not self.is_configured():
                return None
            return ChatAnthropic(
                model=self.settings.anthropic_model,
                api_key=self.settings.anthropic_api_key,
                temperature=temperature,
            )
        if provider == "gemini":
            if not self.is_configured():
                return None
            return ChatGoogleGenerativeAI(
                model=self.settings.gemini_model,
                google_api_key=self.settings.gemini_api_key,
                temperature=temperature,
            )
        if provider == "mistral":
            if not self.is_configured():
                return None
            return ChatMistralAI(
                model=self.settings.mistral_model,
                api_key=self.settings.mistral_api_key,
                temperature=temperature,
            )
        return None
