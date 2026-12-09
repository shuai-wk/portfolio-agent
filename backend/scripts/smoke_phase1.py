from uuid import uuid4

import psycopg

from app.config import get_settings
from app.db import PgVectorRepo, insert_documents
from app.identity import create_visitor_token, hash_visitor_token
from app.tenant_store import TenantStore


def main() -> None:
    settings = get_settings()
    tenant_a = uuid4()
    tenant_b = uuid4()

    with psycopg.connect(settings.database_url) as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO tenants (id, slug, name)
            VALUES (%s, %s, 'Phase 1 Smoke A'), (%s, %s, 'Phase 1 Smoke B')
            """,
            (tenant_a, f"phase1-a-{tenant_a}", tenant_b, f"phase1-b-{tenant_b}"),
        )

    try:
        store_a = TenantStore(settings.database_url, tenant_a)
        store_b = TenantStore(settings.database_url, tenant_b)
        insert_documents(
            settings.database_url,
            tenant_a,
            [
                {
                    "content": "tenant-a document",
                    "embedding": [0.01] * settings.embedding_dim,
                    "metadata": {},
                }
            ],
        )
        insert_documents(
            settings.database_url,
            tenant_b,
            [
                {
                    "content": "tenant-b document",
                    "embedding": [0.01] * settings.embedding_dim,
                    "metadata": {},
                }
            ],
        )
        repo_a = PgVectorRepo(settings.database_url, tenant_id=tenant_a)
        assert [row["content"] for row in repo_a.search([0.01] * settings.embedding_dim)] == [
            "tenant-a document"
        ]

        visitor_a = store_a.create_visitor({"purpose": "smoke"})
        visitor_b = store_b.create_visitor({"purpose": "smoke"})

        token = create_visitor_token()
        store_a.register_visitor_token(visitor_a["id"], hash_visitor_token(token))
        assert store_a.resolve_visitor_token(hash_visitor_token(token)) is not None
        assert store_b.resolve_visitor_token(hash_visitor_token(token)) is None

        conversation = store_a.create_conversation(visitor_a["id"], title="Smoke")
        store_a.append_message(
            conversation["id"],
            visitor_a["id"],
            role="user",
            content="memory smoke test",
            client_message_id="smoke-message-1",
        )
        assert len(store_a.list_messages(conversation["id"], visitor_a["id"])) == 1

        memory = store_a.create_memory(
            visitor_a["id"],
            kind="preference",
            content="Prefers concise answers.",
            embedding=[0.01] * settings.embedding_dim,
            dedupe_key="answer-style",
        )
        assert len(store_a.list_memories_for_admin(visitor_a["id"])) == 1
        assert store_a.list_conversations(visitor_b["id"]) == []
        assert store_a.list_memories_for_admin(visitor_b["id"]) == []

        assert store_a.soft_delete_memory(memory["id"], actor_id="smoke-admin")
        assert store_a.list_memories_for_admin(visitor_a["id"]) == []
        print("Phase 1 smoke check passed: tenant, visitor, conversation, message, memory")
    finally:
        with psycopg.connect(settings.database_url) as conn, conn.cursor() as cur:
            cur.execute(
                "DELETE FROM tenants WHERE id IN (%s, %s)",
                (tenant_a, tenant_b),
            )


if __name__ == "__main__":
    main()
