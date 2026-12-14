"""Exercise incremental summaries and trace replay with temporary PostgreSQL data."""

from collections.abc import Iterator
from uuid import uuid4

import psycopg

from app.agent import Agent
from app.config import get_settings
from app.context import ContextBuilder, count_tokens
from app.conversation_service import ConversationService
from app.db import PgVectorRepo, insert_documents
from app.embeddings import build_embedder
from app.llm import LangfuseLLM
from app.memory import EXTRACTION_PROMPT
from app.summary import SUMMARY_PROMPT
from app.tenant_store import TenantStore


class LocalChat:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def invoke(self, prompt: str) -> str:
        if prompt.startswith(SUMMARY_PROMPT):
            return '{"summary":"之前讨论了向量检索"}'
        if prompt.startswith(EXTRACTION_PROMPT):
            return '{"memories":[]}'
        self.prompts.append(prompt)
        return "使用 pgvector 检索 [1]"

    def stream(self, prompt: str) -> Iterator[str]:
        yield self.invoke(prompt)


def main() -> None:
    settings = get_settings()
    tenant = uuid4()
    dsn = settings.database_url
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "INSERT INTO tenants (id, slug, name) VALUES (%s, %s, 'Phase 4 smoke')",
            (tenant, f"phase4-{tenant}"),
        )
    try:
        store = TenantStore(dsn, tenant)
        visitor = store.create_visitor()["id"]
        other = store.create_visitor()["id"]
        conversation = store.create_conversation(visitor)["id"]
        model = LocalChat()
        embedder = build_embedder(settings)
        vector = embedder.embed("向量检索")
        insert_documents(
            dsn,
            tenant,
            [{"content": "向量检索" * 500, "embedding": vector, "metadata": {"source": "demo"}}],
        )
        memory = store.create_memory(
            visitor,
            kind="preference",
            content="回答风格：简洁",
            embedding=vector,
            dedupe_key="style",
        )
        agent = Agent(
            embedder,
            PgVectorRepo(dsn, tenant_id=tenant),
            LangfuseLLM(model),
            context=ContextBuilder(window=3200, reserve=512),
        )
        service = ConversationService(agent, store, background=False)
        for i in range(6):
            service.ask(visitor, conversation, question=f"向量检索问题 {i}")
        stream = list(service.stream(visitor, conversation, question="再详细解释下？"))
        assert stream[-1][0] == "done"
        done = stream[-1][1]
        assert "回答风格" not in str(stream)
        request_id = done["context"]["request_id"]
        trace = store.get_context_trace(conversation, visitor, request_id)
        assert trace and trace["context_snapshot"] == model.prompts[-1]
        assert trace["tokens_used"] == count_tokens(model.prompts[-1]) <= trace["token_budget"]
        assert trace["truncated"] and not trace["fallback_used"]
        assert {item["kind"] for item in trace["included_items"]} == {
            "system",
            "question",
            "history",
            "memory",
            "document",
            "summary",
        }
        assert any(item.get("id") == str(memory["id"]) for item in trace["included_items"])
        assert any(item["reason"] == "summarized" for item in trace["dropped_items"])
        assert done["sources"][0]["content"] in model.prompts[-1]
        assert not store.get_context_trace(conversation, other, request_id)
        assert not store.get_context_trace(uuid4(), visitor, request_id)
        assert not TenantStore(dsn, uuid4()).get_context_trace(conversation, visitor, request_id)
        assert store.load_context_history(conversation, other) == (None, [])
        summary, recent = store.load_context_history(conversation, visitor)
        assert summary and summary["version"] == 1 and len(recent) == 8
        assert store.save_summary(conversation, visitor, summary) is None
        for i in range(3):
            result = service.ask(visitor, conversation, question=f"新追问 {i}")
        latest, recent = store.load_context_history(conversation, visitor)
        assert latest and latest["version"] == 2 and len(recent) == 8
        assert latest["to_message_id"] != summary["to_message_id"]
        replay = store.get_context_trace(conversation, visitor, result["context"]["request_id"])
        assert replay and replay["context_snapshot"] == model.prompts[-1]
        print(
            f"Phase 4 passed: {len(model.prompts)} requests, 2 summaries, "
            f"budget {trace['tokens_used']}/{trace['token_budget']}, scoped replay"
        )
    finally:
        with psycopg.connect(dsn) as conn:
            conn.execute("DELETE FROM tenants WHERE id = %s", (tenant,))


if __name__ == "__main__":
    main()
