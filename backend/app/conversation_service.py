from collections.abc import Iterator
from functools import partial
from typing import Any
from uuid import UUID

from .agent import Agent
from .memory import MemoryService
from .tenant_store import TenantStore


class ConversationService:
    def __init__(
        self, agent: Agent, store: TenantStore, memory: MemoryService | None = None
    ) -> None:
        self.agent = agent
        self.store = store
        self.memory = memory or MemoryService(agent.memory_llm, agent.embedder, store)

    def create_conversation(
        self,
        visitor_id: UUID,
        *,
        title: str,
    ) -> dict[str, Any]:
        return self.store.create_conversation(visitor_id, title=title)

    def list_conversations(self, visitor_id: UUID) -> list[dict[str, Any]]:
        return self.store.list_conversations(visitor_id)

    def list_messages(
        self,
        visitor_id: UUID,
        conversation_id: UUID,
    ) -> list[dict[str, Any]]:
        self._require_conversation(visitor_id, conversation_id)
        return self.store.list_messages(conversation_id, visitor_id)

    def ask(
        self,
        visitor_id: UUID,
        conversation_id: UUID,
        *,
        question: str,
        client_message_id: str | None = None,
    ) -> dict[str, Any]:
        self._require_conversation(visitor_id, conversation_id)
        history = self.store.list_messages(conversation_id, visitor_id)
        user_message = self.store.append_message(
            conversation_id,
            visitor_id,
            role="user",
            content=question,
            client_message_id=client_message_id,
        )
        result = self.agent.invoke(
            question, history=history, recall=partial(self.memory.recall, visitor_id)
        )
        assistant_message = self.store.append_message(
            conversation_id,
            visitor_id,
            role="assistant",
            content=result["answer"],
            client_message_id=(
                f"{client_message_id}:assistant" if client_message_id else None
            ),
            metadata={"sources": result["sources"]},
        )
        self.memory.remember(visitor_id, user_message["id"], user_message["content"])
        return {
            "conversation_id": conversation_id,
            "user_message_id": user_message["id"],
            "assistant_message_id": assistant_message["id"],
            "answer": result["answer"],
            "sources": result["sources"],
        }

    def stream(
        self,
        visitor_id: UUID,
        conversation_id: UUID,
        *,
        question: str,
        client_message_id: str | None = None,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        self._require_conversation(visitor_id, conversation_id)
        history = self.store.list_messages(conversation_id, visitor_id)
        user_message = self.store.append_message(
            conversation_id,
            visitor_id,
            role="user",
            content=question,
            client_message_id=client_message_id,
        )

        def events() -> Iterator[tuple[str, dict[str, Any]]]:
            sources: list[dict[str, Any]] = []
            for event, data in self.agent.stream(
                question, history=history, recall=partial(self.memory.recall, visitor_id)
            ):
                if event == "sources":
                    sources = data.get("sources", [])
                if event == "done":
                    assistant_message = self.store.append_message(
                        conversation_id,
                        visitor_id,
                        role="assistant",
                        content=data["answer"],
                        client_message_id=(
                            f"{client_message_id}:assistant"
                            if client_message_id
                            else None
                        ),
                        metadata={"sources": sources},
                    )
                    self.memory.remember(visitor_id, user_message["id"], user_message["content"])
                    data = {
                        **data,
                        "conversation_id": str(conversation_id),
                        "user_message_id": str(user_message["id"]),
                        "assistant_message_id": str(assistant_message["id"]),
                    }
                yield event, data

        return events()

    def _require_conversation(
        self,
        visitor_id: UUID,
        conversation_id: UUID,
    ) -> dict[str, Any]:
        conversation = self.store.get_conversation(conversation_id, visitor_id)
        if conversation is None:
            raise LookupError("conversation not found")
        return conversation
