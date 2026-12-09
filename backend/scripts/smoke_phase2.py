from collections.abc import Iterator
from typing import Any
from uuid import uuid4

import psycopg

from app.config import get_settings
from app.conversation_service import ConversationService
from app.tenant_store import TenantStore


class FakeAgent:
    def __init__(self) -> None:
        self.histories: list[list[dict[str, Any]]] = []

    def invoke(
        self,
        question: str,
        history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        self.histories.append(history or [])
        return {
            "answer": f"answer: {question}",
            "sources": [],
        }

    def stream(
        self,
        question: str,
        history: list[dict[str, Any]] | None = None,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        self.histories.append(history or [])
        answer = f"answer: {question}"
        yield ("sources", {"sources": []})
        yield ("token", {"token": answer})
        yield ("done", {"answer": answer, "sources": []})


def main() -> None:
    settings = get_settings()
    tenant_id = uuid4()
    with psycopg.connect(settings.database_url) as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO tenants (id, slug, name) VALUES (%s, %s, 'Phase 2 Smoke')",
            (tenant_id, f"phase2-{tenant_id}"),
        )

    try:
        store = TenantStore(settings.database_url, tenant_id)
        visitor = store.create_visitor({"purpose": "phase2-smoke"})
        conversation = store.create_conversation(visitor["id"], title="Phase 2")
        agent = FakeAgent()
        service = ConversationService(agent, store)

        first = service.ask(
            visitor["id"],
            conversation["id"],
            question="第一问",
        )
        second = service.ask(
            visitor["id"],
            conversation["id"],
            question="第二问",
        )
        messages = service.list_messages(visitor["id"], conversation["id"])

        assert first["answer"] == "answer: 第一问"
        assert second["answer"] == "answer: 第二问"
        assert len(messages) == 4
        assert [message["role"] for message in messages] == [
            "user",
            "assistant",
            "user",
            "assistant",
        ]
        assert agent.histories[1][0]["content"] == "第一问"
        assert agent.histories[1][1]["content"] == "answer: 第一问"

        stream_events = list(
            service.stream(
                visitor["id"],
                conversation["id"],
                question="流式第三问",
            )
        )
        assert stream_events[-1][0] == "done"
        assert len(service.list_messages(visitor["id"], conversation["id"])) == 6
        print("Phase 2 smoke check passed: persistent multi-turn conversation")
    finally:
        with psycopg.connect(settings.database_url) as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM tenants WHERE id = %s", (tenant_id,))


if __name__ == "__main__":
    main()
