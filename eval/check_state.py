"""Exercise actual tenant boundaries, out-of-order writes and outbox recovery."""

import time
from uuid import uuid4

import psycopg

from app.config import get_settings
from app.context import ContextBuilder
from app.embeddings import build_embedder
from app.memory import MemoryFact
from app.tenant_store import TenantStore
from app.worker import JobQueue


def main() -> None:
    settings = get_settings()
    dsn = settings.database_url
    if "@eval-db:5432/benchmark" not in dsn or not __debug__:
        raise RuntimeError("Dedicated benchmark database and enabled assertions required")
    a, b = uuid4(), uuid4()
    with psycopg.connect(dsn) as db:
        for tenant in (a, b):
            db.execute(
                "INSERT INTO tenants (id, slug, name) VALUES (%s,%s,'QA')", (tenant, f"qa-{tenant}")
            )
    try:
        own, other = TenantStore(dsn, a), TenantStore(dsn, b)
        visitor = own.create_visitor()["id"]
        conversation = own.create_conversation(visitor)["id"]
        embedder = build_embedder(settings)
        writes = []
        for value in ("简洁", "详细"):
            fact = MemoryFact(key="style", value=value, confidence=1.0, importance=0.9)
            message = own.append_message(conversation, visitor, role="user", content=fact.content)
            vector = embedder.embed(fact.content)
            writes.append((visitor, message["id"], [(fact, vector)]))
            own.save_memories(*writes[-1])
        own.save_memories(*writes[0])
        assert own.recall_memories(visitor, vector) == ["回答风格：详细"]
        memory = own.list_memories_for_admin(visitor)[0]
        rid = str(uuid4())
        plan = ContextBuilder().build("问题", docs=[], history=[], memories=[memory])
        own.save_context_trace(conversation, visitor, rid, plan)
        assert own.get_context_trace(conversation, visitor, rid)
        assert other.get_context_trace(conversation, visitor, rid) is None
        assert other.get_conversation(conversation, visitor) is None
        assert not other.list_messages(conversation, visitor)
        assert not other.list_memories_for_admin(visitor)
        assert not other.recall_memories(visitor, vector)
        assert other.admin_overview(visitor) is None
        assert other.admin_change(visitor, memory["id"]) is None
        assert own.recall_memories(visitor, vector) == ["回答风格：详细"]
        print("Tenant boundaries and late conflict OK")
        own.append_message(
            conversation, visitor, role="assistant", content="收到", job_source_id=message["id"]
        )
        queue = JobQueue(dsn, a)
        assert JobQueue(dsn, b).claim() is None
        task = queue.claim()
        assert task and task["attempts"] == 1
        queue.finish(task, "TimeoutError")
        second = queue.claim()
        assert second and second["id"] != task["id"]
        queue.finish(second)
        time.sleep(2.1)
        retry = queue.claim()
        assert retry and retry["id"] == task["id"] and retry["attempts"] == 2
        queue.finish(task, "StaleResult")
        queue.finish(retry)
        with psycopg.connect(dsn) as db:
            assert (
                db.execute(
                    "SELECT count(*) FROM background_jobs WHERE tenant_id=%s AND state='done'", (a,)
                ).fetchone()[0]
                == 2
            )
        assert own.admin_change(visitor) == 1
        own.save_memories(*writes[-1])
        assert not own.recall_memories(visitor, vector)
        print("Outbox retry, stale completion and memory reset OK")
    finally:
        with psycopg.connect(dsn) as db:
            db.execute("DELETE FROM tenants WHERE id IN (%s,%s)", (a, b))


if __name__ == "__main__":
    main()
