from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb


class TenantStore:
    """Tenant-scoped persistence API for anonymous visitors and agent state."""

    def __init__(
        self,
        dsn: str,
        tenant_id: UUID,
        *,
        visitor_retention_days: int = 365,
        conversation_retention_days: int = 90,
        memory_retention_days: int = 365,
        connect: Callable[..., Any] = psycopg.connect,
    ) -> None:
        self.dsn = dsn
        self.tenant_id = tenant_id
        self.visitor_retention_days = visitor_retention_days
        self.conversation_retention_days = conversation_retention_days
        self.memory_retention_days = memory_retention_days
        self._connect = connect

    def _connection(self) -> Any:
        return self._connect(self.dsn, row_factory=dict_row)

    @staticmethod
    def _expiry(days: int) -> datetime:
        return datetime.now(UTC) + timedelta(days=days)

    def create_visitor(self, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        visitor_id = uuid4()
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO visitors (id, tenant_id, metadata, expires_at)
                VALUES (%s, %s, %s, %s)
                RETURNING id, tenant_id, created_at, last_seen_at, expires_at, metadata
                """,
                (
                    visitor_id,
                    self.tenant_id,
                    Jsonb(metadata or {}),
                    self._expiry(self.visitor_retention_days),
                ),
            )
            return cur.fetchone()

    def register_visitor_token(
        self,
        visitor_id: UUID,
        token_hash: str,
        *,
        expires_at: datetime | None = None,
    ) -> dict[str, Any]:
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO visitor_tokens (tenant_id, visitor_id, token_hash, expires_at)
                VALUES (%s, %s, %s, %s)
                RETURNING id, tenant_id, visitor_id, created_at, last_seen_at, expires_at
                """,
                (
                    self.tenant_id,
                    visitor_id,
                    token_hash,
                    expires_at or self._expiry(self.visitor_retention_days),
                ),
            )
            return cur.fetchone()

    def resolve_visitor_token(self, token_hash: str) -> dict[str, Any] | None:
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT v.id, v.tenant_id, v.metadata, v.created_at, v.expires_at
                FROM visitor_tokens t
                JOIN visitors v
                  ON v.id = t.visitor_id AND v.tenant_id = t.tenant_id
                WHERE t.tenant_id = %s
                  AND t.token_hash = %s
                  AND t.expires_at > now()
                  AND v.expires_at > now()
                """,
                (self.tenant_id, token_hash),
            )
            visitor = cur.fetchone()
            if visitor is None:
                return None
            cur.execute(
                """
                UPDATE visitor_tokens
                SET last_seen_at = now()
                WHERE tenant_id = %s AND token_hash = %s
                """,
                (self.tenant_id, token_hash),
            )
            cur.execute(
                """
                UPDATE visitors
                SET last_seen_at = now()
                WHERE tenant_id = %s AND id = %s
                """,
                (self.tenant_id, visitor["id"]),
            )
            return visitor

    def create_conversation(
        self,
        visitor_id: UUID,
        *,
        title: str = "新会话",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO conversations (
                    tenant_id, visitor_id, title, metadata, expires_at
                )
                SELECT %s, id, %s, %s, %s
                FROM visitors
                WHERE tenant_id = %s AND id = %s AND expires_at > now()
                RETURNING id, tenant_id, visitor_id, title, status, metadata,
                          created_at, updated_at, last_message_at, expires_at
                """,
                (
                    self.tenant_id,
                    title,
                    Jsonb(metadata or {}),
                    self._expiry(self.conversation_retention_days),
                    self.tenant_id,
                    visitor_id,
                ),
            )
            return cur.fetchone()

    def list_conversations(self, visitor_id: UUID) -> list[dict[str, Any]]:
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, tenant_id, visitor_id, title, status, metadata,
                       created_at, updated_at, last_message_at, expires_at
                FROM conversations
                WHERE tenant_id = %s AND visitor_id = %s AND expires_at > now()
                ORDER BY updated_at DESC
                """,
                (self.tenant_id, visitor_id),
            )
            return cur.fetchall()

    def get_conversation(
        self,
        conversation_id: UUID,
        visitor_id: UUID,
    ) -> dict[str, Any] | None:
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, tenant_id, visitor_id, title, status, metadata,
                       created_at, updated_at, last_message_at, expires_at
                FROM conversations
                WHERE tenant_id = %s
                  AND id = %s
                  AND visitor_id = %s
                  AND expires_at > now()
                """,
                (self.tenant_id, conversation_id, visitor_id),
            )
            return cur.fetchone()

    def append_message(
        self,
        conversation_id: UUID,
        visitor_id: UUID,
        *,
        role: str,
        content: str,
        client_message_id: str | None = None,
        token_count: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        message_id = uuid4()
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO messages (
                    id, tenant_id, conversation_id, role, content,
                    token_count, client_message_id, metadata
                )
                SELECT %s, c.tenant_id, c.id, %s, %s, %s, %s, %s
                FROM conversations c
                WHERE c.tenant_id = %s AND c.id = %s AND c.visitor_id = %s
                ON CONFLICT (tenant_id, conversation_id, client_message_id)
                DO UPDATE SET client_message_id = EXCLUDED.client_message_id
                RETURNING id, tenant_id, conversation_id, role, content, token_count,
                          client_message_id, metadata, created_at
                """,
                (
                    message_id,
                    role,
                    content,
                    token_count,
                    client_message_id,
                    Jsonb(metadata or {}),
                    self.tenant_id,
                    conversation_id,
                    visitor_id,
                ),
            )
            message = cur.fetchone()
            if message is None:
                raise LookupError("conversation not found for visitor")
            cur.execute(
                """
                UPDATE conversations
                SET updated_at = now(), last_message_at = now()
                WHERE tenant_id = %s AND id = %s AND visitor_id = %s
                """,
                (self.tenant_id, conversation_id, visitor_id),
            )
            return message

    def list_messages(
        self,
        conversation_id: UUID,
        visitor_id: UUID,
    ) -> list[dict[str, Any]]:
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT m.id, m.tenant_id, m.conversation_id, m.role, m.content,
                       m.token_count, m.client_message_id, m.metadata, m.created_at
                FROM messages m
                JOIN conversations c
                  ON c.id = m.conversation_id AND c.tenant_id = m.tenant_id
                WHERE m.tenant_id = %s
                  AND m.conversation_id = %s
                  AND c.visitor_id = %s
                ORDER BY m.created_at
                """,
                (self.tenant_id, conversation_id, visitor_id),
            )
            return cur.fetchall()

    def create_memory(
        self,
        visitor_id: UUID,
        *,
        kind: str,
        content: str,
        embedding: list[float],
        confidence: float = 0.8,
        importance: float = 0.5,
        conversation_id: UUID | None = None,
        source_message_id: UUID | None = None,
        dedupe_key: str | None = None,
        structured_value: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        vec = "[" + ",".join(str(value) for value in embedding) + "]"
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO memories (
                    tenant_id, visitor_id, conversation_id, source_message_id,
                    kind, content, structured_value, embedding, confidence,
                    importance, dedupe_key, expires_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector, %s, %s, %s, %s)
                RETURNING id, tenant_id, visitor_id, kind, content, structured_value,
                          confidence, importance, status, dedupe_key, valid_from,
                          expires_at, created_at, updated_at
                """,
                (
                    self.tenant_id,
                    visitor_id,
                    conversation_id,
                    source_message_id,
                    kind,
                    content,
                    Jsonb(structured_value or {}),
                    vec,
                    confidence,
                    importance,
                    dedupe_key,
                    self._expiry(self.memory_retention_days),
                ),
            )
            memory = cur.fetchone()
            cur.execute(
                """
                INSERT INTO memory_events (
                    tenant_id, memory_id, event_type, actor_type, actor_id
                )
                VALUES (%s, %s, 'created', 'system', 'memory-pipeline')
                """,
                (self.tenant_id, memory["id"]),
            )
            return memory

    def list_memories_for_admin(
        self,
        visitor_id: UUID,
        *,
        include_deleted: bool = False,
    ) -> list[dict[str, Any]]:
        status_filter = "" if include_deleted else "AND status = 'active'"
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT id, tenant_id, visitor_id, conversation_id, kind, content,
                       structured_value, confidence, importance, status, valid_from,
                       expires_at, last_accessed_at, access_count, created_at, updated_at
                FROM memories
                WHERE tenant_id = %s AND visitor_id = %s {status_filter}
                ORDER BY updated_at DESC
                """,
                (self.tenant_id, visitor_id),
            )
            return cur.fetchall()

    def soft_delete_memory(
        self,
        memory_id: UUID,
        *,
        actor_id: str,
    ) -> bool:
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                UPDATE memories
                SET status = 'deleted', updated_at = now()
                WHERE tenant_id = %s AND id = %s AND status <> 'deleted'
                RETURNING id
                """,
                (self.tenant_id, memory_id),
            )
            row = cur.fetchone()
            if row is None:
                return False
            cur.execute(
                """
                INSERT INTO memory_events (
                    tenant_id, memory_id, event_type, actor_type, actor_id
                )
                VALUES (%s, %s, 'deleted', 'admin', %s)
                """,
                (self.tenant_id, memory_id, actor_id),
            )
            cur.execute(
                """
                INSERT INTO admin_audit_logs (
                    tenant_id, actor_id, action, target_type, target_id
                )
                VALUES (%s, %s, 'memory.delete', 'memory', %s)
                """,
                (self.tenant_id, actor_id, str(memory_id)),
            )
            return True
