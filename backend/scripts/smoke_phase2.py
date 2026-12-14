from collections.abc import Iterator
from uuid import uuid4

import psycopg

from app.agent import Agent
from app.config import get_settings
from app.conversation_service import ConversationService
from app.db import PgVectorRepo
from app.embeddings import MockEmbedder
from app.llm import LangfuseLLM
from app.tenant_store import TenantStore


class FakeChat:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def invoke(self, prompt: str) -> str:
        if "Question: " not in prompt:
            return '{"memories":[]}'
        self.prompts.append(prompt)
        return "answer: " + prompt.split("Question: ", 1)[1].splitlines()[0]

    def stream(self, prompt: str) -> Iterator[str]:
        yield self.invoke(prompt)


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
        model = FakeChat()
        agent = Agent(
            MockEmbedder(settings.embedding_dim),
            PgVectorRepo(settings.database_url, tenant_id=tenant_id),
            LangfuseLLM(model),
        )
        service = ConversationService(agent, store, background=False)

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
        assert "User: 第一问" in model.prompts[1]
        assert "Assistant: answer: 第一问" in model.prompts[1]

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
