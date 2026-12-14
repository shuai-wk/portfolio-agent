from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .context import PROMPT_VERSION, ContextPlan, Row, count_tokens
from .memory import MemoryFact, decide_update, rank_memories


class RequestConflict(ValueError):
    pass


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

    @contextmanager
    def request_lock(self, conversation_id: UUID, key: str) -> Iterator[None]:
        # Session lock survives transaction boundaries and closes on disconnect.
        with self._connection() as conn:
            conn.autocommit = True
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT pg_try_advisory_lock(hashtextextended(%s, 0)) AS acquired",
                    (f"{self.tenant_id}:{conversation_id}:{key}",),
                )
                if not cur.fetchone()["acquired"]:
                    raise RequestConflict("该消息正在处理中，请稍后重试。")
            yield

    def find_turn(
        self,
        conversation_id: UUID,
        visitor_id: UUID,
        key: str,
    ) -> tuple[Row | None, Row | None]:
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT m.id, m.role, m.content, m.metadata, m.client_message_id
                FROM messages m JOIN conversations c
                    ON c.id = m.conversation_id AND c.tenant_id = m.tenant_id
                WHERE c.tenant_id = %s AND c.id = %s AND c.visitor_id = %s
                  AND c.expires_at > now() AND m.client_message_id IN (%s, %s)
                """,
                (self.tenant_id, conversation_id, visitor_id, key, key + ":assistant"),
            )
            rows = {row["client_message_id"]: row for row in cur.fetchall()}
            return rows.get(key), rows.get(key + ":assistant")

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
        job_source_id: UUID | None = None,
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
            if message["role"] != role or message["content"] != content:
                raise RequestConflict("消息编号已用于其他内容。")
            if job_source_id is not None:
                # Outbox and answer commit together. No prompt, secret or answer in the queue.
                cur.execute(
                    """
                    INSERT INTO background_jobs (tenant_id, message_id, kind)
                    SELECT tenant_id, id, unnest(ARRAY['memory','summary'])
                    FROM messages WHERE tenant_id = %s AND conversation_id = %s
                        AND id = %s AND role = 'user'
                    ON CONFLICT DO NOTHING
                    """,
                    (self.tenant_id, conversation_id, job_source_id),
                )
            context = (metadata or {}).get("context", {})
            if "fallback_used" in context.get("notices", []) and context.get("request_id"):
                cur.execute(
                    """
                    UPDATE context_traces SET fallback_used = true
                    WHERE tenant_id = %s AND visitor_id = %s AND conversation_id = %s
                        AND request_id = %s
                    """,
                    (self.tenant_id, visitor_id, conversation_id, context["request_id"]),
                )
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
                ORDER BY m.created_at, m.id
                """,
                (self.tenant_id, conversation_id, visitor_id),
            )
            return cur.fetchall()

    def load_context_history(
        self,
        conversation_id: UUID,
        visitor_id: UUID,
    ) -> tuple[Row | None, list[Row]]:
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT s.id, s.version, s.content, s.from_message_id, s.to_message_id,
                       last_message.created_at AS through_time
                FROM conversation_summaries s
                JOIN conversations c ON c.tenant_id = s.tenant_id AND c.id = s.conversation_id
                JOIN messages last_message ON last_message.tenant_id = c.tenant_id
                    AND last_message.conversation_id = c.id AND last_message.id = s.to_message_id
                WHERE c.tenant_id = %s AND c.id = %s AND c.visitor_id = %s
                    AND c.expires_at > now()
                ORDER BY s.version DESC LIMIT 1
                """,
                (self.tenant_id, conversation_id, visitor_id),
            )
            summary = cur.fetchone()
            cur.execute(
                """
                SELECT m.id, m.role, m.content FROM messages m
                JOIN conversations c ON c.tenant_id = m.tenant_id AND c.id = m.conversation_id
                WHERE c.tenant_id = %s AND c.id = %s AND c.visitor_id = %s
                    AND c.expires_at > now()
                    AND (m.created_at, m.id) > (coalesce(%s::timestamptz, '-infinity'), %s::uuid)
                ORDER BY m.created_at, m.id
                """,
                (
                    self.tenant_id,
                    conversation_id,
                    visitor_id,
                    summary["through_time"] if summary else None,
                    summary["to_message_id"] if summary else None,
                ),
            )
            return summary, cur.fetchall()

    def save_summary(
        self,
        conversation_id: UUID,
        visitor_id: UUID,
        summary: Row,
    ) -> Row | None:
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO conversation_summaries (
                    tenant_id, conversation_id, content, token_count,
                    from_message_id, to_message_id, version
                )
                SELECT c.tenant_id, c.id, %s, %s, a.id, b.id, %s
                FROM conversations c
                JOIN messages a ON a.tenant_id = c.tenant_id AND a.conversation_id = c.id
                JOIN messages b ON b.tenant_id = c.tenant_id AND b.conversation_id = c.id
                WHERE c.tenant_id = %s AND c.id = %s AND c.visitor_id = %s
                    AND c.expires_at > now() AND a.id = %s AND b.id = %s
                ON CONFLICT (tenant_id, conversation_id, version) DO NOTHING
                RETURNING id, version, content, from_message_id, to_message_id
                """,
                (
                    summary["content"],
                    count_tokens(summary["content"]),
                    summary["version"],
                    self.tenant_id,
                    conversation_id,
                    visitor_id,
                    summary["from_message_id"],
                    summary["to_message_id"],
                ),
            )
            return cur.fetchone()

    def save_context_trace(
        self,
        conversation_id: UUID,
        visitor_id: UUID,
        request_id: str,
        plan: ContextPlan,
    ) -> None:
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO context_traces (
                    tenant_id, conversation_id, visitor_id, request_id, prompt_version,
                    token_budget, tokens_used, included_items, dropped_items,
                    context_snapshot, truncated, fallback_used
                )
                SELECT tenant_id, id, visitor_id, %s, %s, %s, %s, %s, %s, %s, %s, %s
                FROM conversations
                WHERE tenant_id = %s AND id = %s AND visitor_id = %s AND expires_at > now()
                RETURNING id
                """,
                (
                    request_id,
                    PROMPT_VERSION,
                    plan.budget,
                    plan.used,
                    Jsonb(plan.included),
                    Jsonb(plan.dropped),
                    plan.prompt,
                    plan.truncated,
                    plan.fallback,
                    self.tenant_id,
                    conversation_id,
                    visitor_id,
                ),
            )
            if not cur.fetchone():
                raise LookupError("conversation unavailable for trace")

    def get_context_trace(
        self,
        conversation_id: UUID,
        visitor_id: UUID,
        request_id: str,
    ) -> Row | None:
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT t.*, m.metadata->'context'->'provider_usage' AS provider_usage,
                       m.metadata->'context'->'notices' AS notices
                FROM context_traces t
                JOIN conversations c ON c.tenant_id = t.tenant_id AND c.id = t.conversation_id
                    AND c.visitor_id = t.visitor_id
                LEFT JOIN messages m ON m.tenant_id = c.tenant_id AND m.conversation_id = c.id
                    AND m.role = 'assistant' AND m.metadata->'context'->>'request_id' = t.request_id
                JOIN visitors v ON v.id = t.visitor_id AND v.tenant_id = t.tenant_id
                WHERE t.tenant_id = %s AND t.conversation_id = %s AND t.visitor_id = %s
                    AND t.request_id = %s AND c.expires_at > now() AND v.expires_at > now()
                """,
                (self.tenant_id, conversation_id, visitor_id, request_id),
            )
            return cur.fetchone()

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
        with self._connection() as conn, conn.cursor() as cur:
            return self._insert_memory(
                cur,
                visitor_id,
                kind=kind,
                content=content,
                embedding=embedding,
                confidence=confidence,
                importance=importance,
                conversation_id=conversation_id,
                source_message_id=source_message_id,
                dedupe_key=dedupe_key,
                structured_value=structured_value or {},
                valid_from=datetime.now(UTC),
            )

    def _insert_memory(
        self,
        cur: psycopg.Cursor,
        visitor_id: UUID,
        *,
        kind: str,
        content: str,
        embedding: list[float],
        confidence: float,
        importance: float,
        conversation_id: UUID | None,
        source_message_id: UUID | None,
        dedupe_key: str | None,
        structured_value: dict[str, Any],
        valid_from: datetime,
        supersedes_id: UUID | None = None,
    ) -> dict[str, Any]:
        cur.execute(
            """
            INSERT INTO memories (
                tenant_id, visitor_id, conversation_id, source_message_id,
                kind, content, structured_value, embedding, confidence,
                importance, dedupe_key, expires_at, valid_from, supersedes_id
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector, %s, %s, %s, %s, %s, %s)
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
                Jsonb(structured_value),
                str(embedding),
                confidence,
                importance,
                dedupe_key,
                valid_from + timedelta(days=self.memory_retention_days),
                valid_from,
                supersedes_id,
            ),
        )
        memory = cur.fetchone()
        self._memory_event(cur, memory["id"], "created", source_message_id)
        return memory

    def _memory_event(
        self,
        cur: psycopg.Cursor,
        memory_id: UUID,
        event: str,
        source_id: UUID | None,
    ) -> None:
        cur.execute(
            """
            INSERT INTO memory_events (
                tenant_id, memory_id, event_type, actor_type, actor_id, payload
            )
            VALUES (%s, %s, %s, 'system', 'memory-pipeline', %s)
            """,
            (
                self.tenant_id,
                memory_id,
                event,
                Jsonb({"source_message_id": str(source_id)} if source_id else {}),
            ),
        )

    def _expire_memories(self, cur: psycopg.Cursor, visitor_id: UUID) -> None:
        cur.execute(
            """
            WITH expired AS (
                UPDATE memories SET status = 'expired', updated_at = now()
                WHERE tenant_id = %s AND visitor_id = %s AND status = 'active'
                  AND expires_at <= now()
                RETURNING tenant_id, id
            )
            INSERT INTO memory_events (tenant_id, memory_id, event_type, actor_type)
            SELECT tenant_id, id, 'expired', 'system' FROM expired
            """,
            (self.tenant_id, visitor_id),
        )

    def save_memories(
        self,
        visitor_id: UUID,
        message_id: UUID,
        facts: list[tuple[MemoryFact, list[float]]],
    ) -> None:
        with self._connection() as conn, conn.cursor() as cur:
            # Serialize writes per visitor, including two concurrent first mentions.
            cur.execute(
                """
                SELECT m.conversation_id, m.created_at, m.content,
                       (v.metadata->>'memory_reset_at')::timestamptz AS reset_at
                FROM messages m
                JOIN conversations c ON c.tenant_id = m.tenant_id AND c.id = m.conversation_id
                JOIN visitors v ON v.tenant_id = c.tenant_id AND v.id = c.visitor_id
                WHERE m.tenant_id = %s AND v.id = %s AND m.id = %s AND m.role = 'user'
                  AND c.expires_at > now() AND v.expires_at > now()
                FOR UPDATE OF v
                """,
                (self.tenant_id, visitor_id, message_id),
            )
            source = cur.fetchone()
            if not source:
                raise LookupError("invalid memory source")
            if source.get("reset_at") and source["created_at"] <= source["reset_at"]:
                return
            self._expire_memories(cur, visitor_id)
            for fact, embedding in facts:
                if fact.value not in source["content"]:
                    continue
                cur.execute(
                    """
                    SELECT id, status, structured_value, confidence, valid_from, expires_at,
                           updated_at, 1 - (embedding <=> %s::vector) AS similarity
                    FROM memories
                    WHERE tenant_id = %s AND visitor_id = %s AND dedupe_key = %s
                    ORDER BY valid_from DESC LIMIT 1 FOR UPDATE
                    """,
                    (str(embedding), self.tenant_id, visitor_id, fact.key),
                )
                old = cur.fetchone()
                at = source["created_at"]
                action = decide_update(old, fact, at)
                if action == "ignore":
                    continue
                if action == "merge":
                    cur.execute(
                        """
                        UPDATE memories SET confidence = greatest(confidence, %s),
                            importance = greatest(importance, %s), valid_from = %s,
                            conversation_id = %s, source_message_id = %s,
                            content = %s, structured_value = %s, embedding = %s::vector,
                            expires_at = %s, updated_at = now()
                        WHERE tenant_id = %s AND visitor_id = %s AND id = %s
                        """,
                        (
                            fact.confidence,
                            fact.importance,
                            at,
                            source["conversation_id"],
                            message_id,
                            fact.content,
                            Jsonb({"value": fact.value}),
                            str(embedding),
                            at + timedelta(days=self.memory_retention_days),
                            self.tenant_id,
                            visitor_id,
                            old["id"],
                        ),
                    )
                    self._memory_event(cur, old["id"], "merged", message_id)
                    continue
                if action == "replace":
                    cur.execute(
                        """
                        UPDATE memories SET status = 'superseded', updated_at = now()
                        WHERE tenant_id = %s AND visitor_id = %s AND id = %s
                        """,
                        (self.tenant_id, visitor_id, old["id"]),
                    )
                    self._memory_event(cur, old["id"], "superseded", message_id)
                self._insert_memory(
                    cur,
                    visitor_id,
                    kind=fact.kind,
                    content=fact.content,
                    embedding=embedding,
                    confidence=fact.confidence,
                    importance=fact.importance,
                    conversation_id=source["conversation_id"],
                    source_message_id=message_id,
                    dedupe_key=fact.key,
                    structured_value={"value": fact.value},
                    valid_from=at,
                    supersedes_id=old["id"] if action == "replace" else None,
                )

    def recall_memories(self, visitor_id: UUID, vector: list[float]) -> list[str]:
        return [item["content"] for item in self.recall_memory_items(visitor_id, vector)]

    def recall_memory_items(self, visitor_id: UUID, vector: list[float]) -> list[Row]:
        with self._connection() as conn, conn.cursor() as cur:
            self._expire_memories(cur, visitor_id)
            cur.execute(
                """
                SELECT id, content, dedupe_key, confidence, importance, valid_from,
                       1 - (embedding <=> %s::vector) AS similarity
                FROM memories
                WHERE tenant_id = %s AND visitor_id = %s AND status = 'active'
                  AND valid_from <= now() AND expires_at > now()
                ORDER BY (dedupe_key IN ('language', 'style')) DESC NULLS LAST, similarity DESC
                LIMIT 30
                """,
                (str(vector), self.tenant_id, visitor_id),
            )
            rows = rank_memories(cur.fetchall(), datetime.now(UTC))
            if not rows:
                return []
            cur.execute(
                """
                WITH accessed AS (
                    UPDATE memories SET last_accessed_at = now(), access_count = access_count + 1
                    WHERE tenant_id = %s AND visitor_id = %s AND id = ANY(%s)
                      AND status = 'active' AND expires_at > now()
                    RETURNING tenant_id, id
                )
                INSERT INTO memory_events (tenant_id, memory_id, event_type, actor_type)
                SELECT tenant_id, id, 'accessed', 'system' FROM accessed
                RETURNING memory_id
                """,
                (self.tenant_id, visitor_id, [row["id"] for row in rows]),
            )
            accessed = {row["memory_id"] for row in cur.fetchall()}
            return [
                {"id": row["id"], "content": row["content"]}
                for row in rows
                if row["id"] in accessed
            ]

    def list_memories_for_admin(
        self,
        visitor_id: UUID,
        *,
        include_deleted: bool = False,
    ) -> list[dict[str, Any]]:
        status_filter = "" if include_deleted else "AND status = 'active'"
        with self._connection() as conn, conn.cursor() as cur:
            self._expire_memories(cur, visitor_id)
            cur.execute(
                f"""
                SELECT id, tenant_id, visitor_id, conversation_id, kind, content,
                       structured_value, dedupe_key, confidence, importance, status, valid_from,
                       expires_at, last_accessed_at, access_count, created_at, updated_at
                FROM memories
                WHERE tenant_id = %s AND visitor_id = %s {status_filter}
                ORDER BY updated_at DESC
                """,
                (self.tenant_id, visitor_id),
            )
            return cur.fetchall()

    def admin_visitors(self) -> list[Row]:
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT v.id, v.last_seen_at, v.created_at,
                    (SELECT count(*) FROM conversations c WHERE c.tenant_id = v.tenant_id
                     AND c.visitor_id = v.id AND c.expires_at > now()) AS conversations
                FROM visitors v WHERE tenant_id = %s AND expires_at > now()
                ORDER BY last_seen_at DESC
                """,
                (self.tenant_id,),
            )
            return cur.fetchall()

    def admin_overview(self, visitor_id: UUID) -> Row | None:
        scope = (self.tenant_id, visitor_id)
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT id FROM visitors WHERE tenant_id = %s AND id = %s AND expires_at > now()",
                scope,
            )
            if not cur.fetchone():
                return None
            self._expire_memories(cur, visitor_id)
            cur.execute(
                """
                SELECT e.id, e.event_type, e.actor_type, e.created_at, m.dedupe_key, m.kind
                FROM memory_events e
                JOIN memories m ON m.id = e.memory_id AND m.tenant_id = e.tenant_id
                WHERE e.tenant_id = %s AND m.visitor_id = %s
                ORDER BY e.created_at DESC, e.id DESC LIMIT 100
                """,
                scope,
            )
            events = cur.fetchall()
            cur.execute(
                """
                SELECT t.request_id, t.conversation_id, t.created_at, c.title,
                       t.truncated, t.fallback_used, t.tokens_used, t.token_budget
                FROM context_traces t
                JOIN conversations c ON t.tenant_id = c.tenant_id AND t.conversation_id = c.id
                    AND c.visitor_id = t.visitor_id
                WHERE t.tenant_id = %s AND t.visitor_id = %s AND c.expires_at > now()
                ORDER BY t.created_at DESC LIMIT 100
                """,
                scope,
            )
            return {"events": events, "traces": cur.fetchall()}

    def admin_change(
        self,
        visitor_id: UUID,
        memory_id: UUID | None = None,
        fact: MemoryFact | None = None,
        embedding: list[float] | None = None,
    ) -> int | None:
        """Lock in the same order as extraction. Audit the mutation in its transaction."""
        scope = (self.tenant_id, visitor_id)
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT id FROM visitors WHERE tenant_id = %s AND id = %s "
                "AND expires_at > now() FOR UPDATE",
                scope,
            )
            if not cur.fetchone():
                return None
            self._expire_memories(cur, visitor_id)
            if fact is not None:
                if not memory_id or not embedding:
                    raise ValueError("editing requires an id and embedding")
                cur.execute(
                    """
                    UPDATE memories SET content = %s, structured_value = %s, embedding = %s::vector,
                        valid_from = clock_timestamp(), updated_at = clock_timestamp()
                    WHERE tenant_id = %s AND visitor_id = %s AND status = 'active'
                        AND id = %s AND dedupe_key = %s RETURNING id
                    """,
                    (
                        fact.content,
                        Jsonb({"value": fact.value}),
                        str(embedding),
                        *scope,
                        memory_id,
                        fact.key,
                    ),
                )
                action = "memory.edit"
            else:
                if memory_id is None:
                    cur.execute(
                        """
                        UPDATE visitors SET metadata = metadata ||
                            jsonb_build_object('memory_reset_at', clock_timestamp())
                        WHERE tenant_id = %s AND id = %s
                        """,
                        scope,
                    )
                cur.execute(
                    """
                    UPDATE memories SET status = 'deleted', updated_at = clock_timestamp()
                    WHERE tenant_id = %s AND visitor_id = %s AND status = 'active'
                        AND (%s::uuid IS NULL OR id = %s) RETURNING id
                    """,
                    (*scope, memory_id, memory_id),
                )
                action = "memory.delete" if memory_id else "memory.reset"
            rows = cur.fetchall()
            if memory_id and not rows:
                return 0
            for row in rows:
                cur.execute(
                    """
                    INSERT INTO memory_events
                        (tenant_id, memory_id, event_type, actor_type, actor_id)
                    VALUES (%s, %s, %s, 'admin', 'owner')
                    """,
                    (self.tenant_id, row["id"], "updated" if fact else "deleted"),
                )
            cur.execute(
                """
                INSERT INTO admin_audit_logs (tenant_id, actor_id, action, target_type, target_id)
                VALUES (%s, 'owner', %s, %s, %s)
                """,
                (
                    self.tenant_id,
                    action,
                    "memory" if memory_id else "visitor",
                    str(memory_id or visitor_id),
                ),
            )
            return len(rows)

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
