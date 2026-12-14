from uuid import UUID

import psycopg

from .tenancy import DEFAULT_TENANT_ID, DEFAULT_TENANT_NAME, DEFAULT_TENANT_SLUG

SCHEMA_VERSION = 4


def build_schema_statements(
    embedding_dim: int,
    *,
    recreate_documents: bool = False,
) -> list[str]:
    if embedding_dim <= 0:
        raise ValueError("embedding_dim must be positive")

    statements = [
        "CREATE EXTENSION IF NOT EXISTS vector",
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version integer PRIMARY KEY,
            applied_at timestamptz NOT NULL DEFAULT now()
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS tenants (
            id uuid PRIMARY KEY,
            slug text NOT NULL UNIQUE,
            name text NOT NULL,
            visitor_retention_days integer NOT NULL DEFAULT 365
                CHECK (visitor_retention_days > 0),
            conversation_retention_days integer NOT NULL DEFAULT 90
                CHECK (conversation_retention_days > 0),
            memory_retention_days integer NOT NULL DEFAULT 365
                CHECK (memory_retention_days > 0),
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now()
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS visitors (
            id uuid PRIMARY KEY,
            tenant_id uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
            created_at timestamptz NOT NULL DEFAULT now(),
            last_seen_at timestamptz NOT NULL DEFAULT now(),
            expires_at timestamptz NOT NULL DEFAULT (now() + interval '365 days'),
            UNIQUE (id, tenant_id)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS visitor_tokens (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            visitor_id uuid NOT NULL,
            token_hash text NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            last_seen_at timestamptz NOT NULL DEFAULT now(),
            expires_at timestamptz NOT NULL DEFAULT (now() + interval '365 days'),
            UNIQUE (token_hash),
            UNIQUE (id, tenant_id),
            FOREIGN KEY (visitor_id, tenant_id)
                REFERENCES visitors(id, tenant_id) ON DELETE CASCADE
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS conversations (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            visitor_id uuid NOT NULL,
            title text NOT NULL DEFAULT '新会话',
            status text NOT NULL DEFAULT 'active'
                CHECK (status IN ('active', 'archived')),
            metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            last_message_at timestamptz,
            expires_at timestamptz NOT NULL
                DEFAULT (now() + interval '90 days'),
            UNIQUE (id, tenant_id),
            FOREIGN KEY (visitor_id, tenant_id)
                REFERENCES visitors(id, tenant_id) ON DELETE CASCADE
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS messages (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            conversation_id uuid NOT NULL,
            role text NOT NULL CHECK (role IN ('system', 'user', 'assistant', 'tool')),
            content text NOT NULL,
            token_count integer NOT NULL DEFAULT 0 CHECK (token_count >= 0),
            client_message_id text,
            metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
            created_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (id, tenant_id),
            UNIQUE (tenant_id, conversation_id, client_message_id),
            FOREIGN KEY (conversation_id, tenant_id)
                REFERENCES conversations(id, tenant_id) ON DELETE CASCADE
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS background_jobs (
            id bigserial PRIMARY KEY,
            tenant_id uuid NOT NULL,
            message_id uuid NOT NULL,
            kind text NOT NULL CHECK (kind IN ('memory','summary')),
            state text NOT NULL DEFAULT 'pending'
                CHECK (state IN ('pending','running','done','failed')),
            attempts integer NOT NULL DEFAULT 0,
            available_at timestamptz NOT NULL DEFAULT now(),
            last_error text,
            updated_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (tenant_id, message_id, kind),
            FOREIGN KEY (message_id, tenant_id) REFERENCES messages(id, tenant_id)
                ON DELETE CASCADE
        )
        """,
        """
        CREATE INDEX IF NOT EXISTS jobs_available_idx
        ON background_jobs (tenant_id, available_at, id)
        WHERE state IN ('pending', 'running')
        """,
        """
        CREATE TABLE IF NOT EXISTS conversation_summaries (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            conversation_id uuid NOT NULL,
            content text NOT NULL,
            token_count integer NOT NULL DEFAULT 0 CHECK (token_count >= 0),
            from_message_id uuid,
            to_message_id uuid,
            version integer NOT NULL DEFAULT 1 CHECK (version > 0),
            created_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (tenant_id, conversation_id, version),
            FOREIGN KEY (conversation_id, tenant_id)
                REFERENCES conversations(id, tenant_id) ON DELETE CASCADE
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS memories (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            visitor_id uuid NOT NULL,
            conversation_id uuid,
            source_message_id uuid,
            kind text NOT NULL
                CHECK (kind IN ('profile', 'preference', 'goal', 'constraint', 'episodic')),
            content text NOT NULL,
            structured_value jsonb NOT NULL DEFAULT '{{}}'::jsonb,
            embedding vector({embedding_dim}) NOT NULL,
            confidence real NOT NULL DEFAULT 0.8 CHECK (confidence BETWEEN 0 AND 1),
            importance real NOT NULL DEFAULT 0.5 CHECK (importance BETWEEN 0 AND 1),
            status text NOT NULL DEFAULT 'active'
                CHECK (status IN ('active', 'superseded', 'deleted', 'expired')),
            dedupe_key text,
            supersedes_id uuid,
            valid_from timestamptz NOT NULL DEFAULT now(),
            expires_at timestamptz NOT NULL DEFAULT (now() + interval '365 days'),
            last_accessed_at timestamptz,
            access_count integer NOT NULL DEFAULT 0 CHECK (access_count >= 0),
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (id, tenant_id),
            FOREIGN KEY (visitor_id, tenant_id)
                REFERENCES visitors(id, tenant_id) ON DELETE CASCADE,
            FOREIGN KEY (conversation_id, tenant_id)
                REFERENCES conversations(id, tenant_id) ON DELETE SET NULL (conversation_id),
            FOREIGN KEY (source_message_id, tenant_id)
                REFERENCES messages(id, tenant_id)
                ON DELETE SET NULL (source_message_id),
            FOREIGN KEY (supersedes_id, tenant_id)
                REFERENCES memories(id, tenant_id)
                ON DELETE SET NULL (supersedes_id)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS memory_events (
            id bigserial PRIMARY KEY,
            tenant_id uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            memory_id uuid NOT NULL,
            event_type text NOT NULL
                CHECK (event_type IN (
                    'created', 'updated', 'merged', 'superseded',
                    'deleted', 'expired', 'accessed'
                )),
            actor_type text NOT NULL
                CHECK (actor_type IN ('system', 'admin', 'visitor')),
            actor_id text,
            payload jsonb NOT NULL DEFAULT '{}'::jsonb,
            created_at timestamptz NOT NULL DEFAULT now(),
            FOREIGN KEY (memory_id, tenant_id)
                REFERENCES memories(id, tenant_id) ON DELETE CASCADE
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS context_traces (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            visitor_id uuid NOT NULL,
            conversation_id uuid NOT NULL,
            request_id text NOT NULL,
            prompt_version text NOT NULL,
            token_budget integer NOT NULL CHECK (token_budget > 0),
            tokens_used integer NOT NULL CHECK (tokens_used >= 0),
            included_items jsonb NOT NULL DEFAULT '[]'::jsonb,
            dropped_items jsonb NOT NULL DEFAULT '[]'::jsonb,
            context_snapshot text NOT NULL,
            truncated boolean NOT NULL DEFAULT false,
            fallback_used boolean NOT NULL DEFAULT false,
            created_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (tenant_id, request_id),
            FOREIGN KEY (visitor_id, tenant_id)
                REFERENCES visitors(id, tenant_id) ON DELETE CASCADE,
            FOREIGN KEY (conversation_id, tenant_id)
                REFERENCES conversations(id, tenant_id) ON DELETE CASCADE
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS admin_audit_logs (
            id bigserial PRIMARY KEY,
            tenant_id uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            actor_id text NOT NULL,
            action text NOT NULL,
            target_type text NOT NULL,
            target_id text,
            payload jsonb NOT NULL DEFAULT '{}'::jsonb,
            created_at timestamptz NOT NULL DEFAULT now()
        )
        """,
    ]

    if recreate_documents:
        statements.append("DROP TABLE IF EXISTS documents")

    statements.extend(
        [
            f"""
            CREATE TABLE IF NOT EXISTS documents (
                id bigserial PRIMARY KEY,
                tenant_id uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
                content text NOT NULL,
                embedding vector({embedding_dim}) NOT NULL,
                metadata jsonb NOT NULL DEFAULT '{{}}'::jsonb,
                created_at timestamptz NOT NULL DEFAULT now()
            )
            """,
            "ALTER TABLE documents ADD COLUMN IF NOT EXISTS tenant_id uuid",
            """
            ALTER TABLE conversations
            ADD COLUMN IF NOT EXISTS expires_at timestamptz NOT NULL
                DEFAULT (now() + interval '90 days')
            """,
            """
            DO $$
            BEGIN
                IF NOT EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = 'documents_tenant_id_fkey'
                ) THEN
                    ALTER TABLE documents
                    ADD CONSTRAINT documents_tenant_id_fkey
                    FOREIGN KEY (tenant_id) REFERENCES tenants(id) ON DELETE CASCADE;
                END IF;
            END
            $$;
            """,
            "CREATE INDEX IF NOT EXISTS visitors_tenant_idx ON visitors (tenant_id)",
            "CREATE INDEX IF NOT EXISTS visitor_tokens_tenant_idx ON visitor_tokens (tenant_id)",
            "CREATE INDEX IF NOT EXISTS conversations_tenant_visitor_idx "
            "ON conversations (tenant_id, visitor_id, updated_at DESC)",
            "CREATE INDEX IF NOT EXISTS conversations_tenant_expiry_idx "
            "ON conversations (tenant_id, expires_at)",
            "CREATE INDEX IF NOT EXISTS messages_tenant_conversation_idx "
            "ON messages (tenant_id, conversation_id, created_at)",
            "CREATE INDEX IF NOT EXISTS summaries_tenant_conversation_idx "
            "ON conversation_summaries (tenant_id, conversation_id, created_at DESC)",
            "CREATE INDEX IF NOT EXISTS memories_tenant_visitor_status_idx "
            "ON memories (tenant_id, visitor_id, status, updated_at DESC)",
            "CREATE INDEX IF NOT EXISTS memories_tenant_expiry_idx "
            "ON memories (tenant_id, expires_at)",
            # Historical versions retain their field key. Only the current one is unique.
            "ALTER TABLE memories DROP CONSTRAINT IF EXISTS "
            "memories_tenant_id_visitor_id_dedupe_key_key",
            "CREATE UNIQUE INDEX IF NOT EXISTS memories_active_key_idx "
            "ON memories (tenant_id, visitor_id, dedupe_key) WHERE status = 'active'",
            """
            DO $$
            BEGIN
                IF EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conrelid = 'memories'::regclass AND confdeltype = 'c'
                      AND conname = 'memories_conversation_id_tenant_id_fkey'
                ) THEN
                    ALTER TABLE memories DROP CONSTRAINT memories_conversation_id_tenant_id_fkey,
                        ADD FOREIGN KEY (conversation_id, tenant_id)
                        REFERENCES conversations(id, tenant_id)
                        ON DELETE SET NULL (conversation_id);
                END IF;
            END
            $$;
            """,
            "CREATE INDEX IF NOT EXISTS memories_embedding_idx "
            "ON memories USING hnsw (embedding vector_cosine_ops)",
            "CREATE INDEX IF NOT EXISTS context_traces_tenant_conversation_idx "
            "ON context_traces (tenant_id, conversation_id, created_at DESC)",
            "CREATE INDEX IF NOT EXISTS admin_audit_logs_tenant_created_idx "
            "ON admin_audit_logs (tenant_id, created_at DESC)",
            "CREATE INDEX IF NOT EXISTS documents_tenant_idx ON documents (tenant_id)",
            "CREATE INDEX IF NOT EXISTS documents_embedding_idx "
            "ON documents USING hnsw (embedding vector_cosine_ops)",
        ]
    )
    return statements


def migrate_schema(
    dsn: str,
    *,
    embedding_dim: int,
    default_tenant_id: UUID = DEFAULT_TENANT_ID,
    default_tenant_slug: str = DEFAULT_TENANT_SLUG,
    default_tenant_name: str = DEFAULT_TENANT_NAME,
    recreate_documents: bool = False,
) -> None:
    statements = build_schema_statements(
        embedding_dim,
        recreate_documents=recreate_documents,
    )
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        for statement in statements[:3]:
            cur.execute(statement)
        cur.execute(
            """
            INSERT INTO tenants (id, slug, name)
            VALUES (%s, %s, %s)
            ON CONFLICT (id) DO UPDATE
            SET slug = EXCLUDED.slug, name = EXCLUDED.name, updated_at = now()
            """,
            (default_tenant_id, default_tenant_slug, default_tenant_name),
        )
        for statement in statements[3:]:
            cur.execute(statement)
        cur.execute(
            "UPDATE documents SET tenant_id = %s WHERE tenant_id IS NULL",
            (default_tenant_id,),
        )
        cur.execute(
            "ALTER TABLE documents ALTER COLUMN tenant_id SET NOT NULL",
        )
        _ensure_vector_dimension(cur, "documents", embedding_dim)
        _ensure_vector_dimension(cur, "memories", embedding_dim)
        cur.execute(
            "INSERT INTO schema_migrations (version) VALUES (%s) ON CONFLICT DO NOTHING",
            (SCHEMA_VERSION,),
        )


def _ensure_vector_dimension(cur: psycopg.Cursor, table: str, embedding_dim: int) -> None:
    cur.execute(
        """
        SELECT format_type(a.atttypid, a.atttypmod) AS vector_type
        FROM pg_attribute a
        JOIN pg_class c ON c.oid = a.attrelid
        WHERE c.relname = %s AND a.attname = 'embedding' AND NOT a.attisdropped
        """,
        (table,),
    )
    row = cur.fetchone()
    expected = f"vector({embedding_dim})"
    if row is None or row[0] == expected:
        return
    cur.execute(f"SELECT count(*) FROM {table}")
    row_count = cur.fetchone()[0]
    if row_count:
        raise RuntimeError(
            f"{table}.embedding uses {row[0]}, expected {expected}; "
            "recreate the index data before changing embedding models"
        )
    cur.execute(
        f"ALTER TABLE {table} ALTER COLUMN embedding TYPE vector({embedding_dim})"
    )
