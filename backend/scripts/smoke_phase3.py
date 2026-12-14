"""Exercise memory persistence with local pgvector and BGE, without calling a chat API."""

import json
from collections.abc import Iterator
from uuid import uuid4

import psycopg

from app.agent import Agent
from app.config import get_settings
from app.conversation_service import ConversationService
from app.db import PgVectorRepo
from app.embeddings import build_embedder
from app.llm import LangfuseLLM
from app.memory import EXTRACTION_PROMPT
from app.tenant_store import TenantStore


class ScriptedLLM:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def invoke(self, prompt: str) -> str:
        if prompt.startswith(EXTRACTION_PROMPT):
            question = json.loads(prompt.removeprefix(EXTRACTION_PROMPT))
            facts = [
                {"key": key, "value": value, "confidence": 0.95, "importance": 0.8}
                for key, value in (
                    ("style", "简洁"),
                    ("style", "详细"),
                    ("focus", "向量检索"),
                    ("focus", "向量搜索"),
                )
                if value in question
            ]
            return json.dumps({"memories": facts})
        self.prompts.append(prompt)
        return "OK"

    def stream(self, prompt: str) -> Iterator[str]:
        yield self.invoke(prompt)


def main() -> None:
    settings = get_settings()
    dsn = settings.database_url
    tenant = uuid4()
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "INSERT INTO tenants (id, slug, name) VALUES (%s, %s, 'Phase 3 smoke')",
            (tenant, f"phase3-{tenant}"),
        )

    try:
        store = TenantStore(dsn, tenant)
        visitor = store.create_visitor()["id"]
        other = store.create_visitor()["id"]
        llm = ScriptedLLM()
        embedder = build_embedder(settings)
        agent = Agent(embedder, PgVectorRepo(dsn, tenant_id=tenant), LangfuseLLM(llm))
        service = ConversationService(agent, store, background=False)
        first = store.create_conversation(visitor)["id"]
        second = store.create_conversation(visitor)["id"]
        question = "我偏好简洁回答，关注向量检索"
        service.ask(visitor, first, question=question, client_message_id="one")
        original = store.list_memories_for_admin(visitor)
        assert len(original) == 2
        query = "项目如何检索向量？"
        events = list(service.stream(visitor, second, question=query))
        assert events[-1][0] == "done"
        assert "回答风格：简洁" in llm.prompts[-1] and "关注方向：向量检索" in llm.prompts[-1]
        assert not events[-1][1]["sources"]
        vector = embedder.embed(query, is_query=True)
        assert not store.recall_memories(other, vector)
        assert not TenantStore(dsn, uuid4()).recall_memories(visitor, vector)

        service.ask(visitor, second, question="我偏好简洁，关注向量搜索")
        assert {m["id"] for m in store.list_memories_for_admin(visitor)} == {
            m["id"] for m in original
        }
        list(service.stream(visitor, second, question="我现在喜欢详细回答"))
        service.ask(visitor, first, question=question, client_message_id="one")
        current = store.list_memories_for_admin(visitor)
        assert len(current) == 2
        style = next(m for m in current if m["kind"] == "preference")
        assert style["content"] == "回答风格：详细"
        assert store.soft_delete_memory(style["id"], actor_id="smoke")
        assert store.recall_memories(visitor, vector) == ["关注方向：向量搜索"]

        with psycopg.connect(dsn) as conn:
            conn.execute(
                "DELETE FROM conversations WHERE tenant_id = %s AND id = %s", (tenant, second)
            )
            conn.execute(
                "UPDATE memories SET expires_at = now() WHERE tenant_id = %s AND status = 'active'",
                (tenant,),
            )
        assert not store.recall_memories(visitor, vector)
        with psycopg.connect(dsn) as conn:
            audit = conn.execute(
                "SELECT DISTINCT event_type FROM memory_events WHERE tenant_id = %s", (tenant,)
            ).fetchall()
        assert {row[0] for row in audit} == {
            "created",
            "merged",
            "accessed",
            "superseded",
            "deleted",
            "expired",
        }
        print(f"Phase 3 passed: {settings.embedding_provider}, dim={len(vector)}, 6 event types")
    finally:
        with psycopg.connect(dsn) as conn:
            conn.execute("DELETE FROM tenants WHERE id = %s", (tenant,))


if __name__ == "__main__":
    main()
