"""In-process conversation memory using a rolling cumulative summary.

Rather than replaying raw turns (which only remembers a fixed window), we keep
a bounded running summary per conversation plus the single most recent turn.
Each new turn folds the previous turn into the summary inside the graph
(`summarize_history_node`), so the summary covers the WHOLE conversation while
staying short — memory does not degrade as the dialogue grows.

Invariant: stored `summary` covers every turn EXCEPT the stored `last_turn`,
which gets folded in on the next request.

In-memory only (resets on restart). Swap the dicts for Redis/DB to persist.
"""

from langchain_core.messages import AIMessage, HumanMessage


class ConversationStore:
    def __init__(self):
        self._summaries: dict[str, str] = {}
        self._last_turn: dict[str, list] = {}

    def get_summary(self, conversation_id: str | None) -> str:
        if not conversation_id:
            return ""
        return self._summaries.get(conversation_id, "")

    def get_last_turn(self, conversation_id: str | None) -> list:
        if not conversation_id:
            return []
        return list(self._last_turn.get(conversation_id, []))

    def save(
        self,
        conversation_id: str | None,
        summary: str,
        user_message: str,
        assistant_answer: str,
    ) -> None:
        if not conversation_id:
            return
        self._summaries[conversation_id] = summary or ""
        self._last_turn[conversation_id] = [
            HumanMessage(content=user_message),
            AIMessage(content=assistant_answer),
        ]

    def reset(self, conversation_id: str | None) -> None:
        if conversation_id:
            self._summaries.pop(conversation_id, None)
            self._last_turn.pop(conversation_id, None)
