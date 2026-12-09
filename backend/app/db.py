import re
from typing import Any, Protocol
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb


class DocumentRepo(Protocol):
    def search(self, vector: list[float], top_k: int = 5) -> list[dict[str, Any]]: ...


class PgVectorRepo:
    def __init__(
        self,
        dsn: str,
        table: str = "documents",
        tenant_id: UUID | None = None,
    ) -> None:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table):
            raise ValueError(f"invalid table name: {table}")
        self.dsn = dsn
        self.table = table
        self.tenant_id = tenant_id

    def search(self, vector: list[float], top_k: int = 5) -> list[dict[str, Any]]:
        vec = "[" + ",".join(str(value) for value in vector) + "]"
        if self.tenant_id is None:
            query = f"""
                SELECT id, content, metadata,
                       1 - (embedding <=> %s::vector) AS score
                FROM {self.table}
                ORDER BY embedding <=> %s::vector
                LIMIT %s
            """
            params: tuple[Any, ...] = (vec, vec, top_k)
        else:
            query = f"""
                SELECT id, content, metadata,
                       1 - (embedding <=> %s::vector) AS score
                FROM {self.table}
                WHERE tenant_id = %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
            """
            params = (vec, self.tenant_id, vec, top_k)
        with psycopg.connect(self.dsn, row_factory=dict_row) as conn, conn.cursor() as cur:
            cur.execute(query, params)
            return [
                {
                    "id": row["id"],
                    "content": row["content"],
                    "metadata": row["metadata"],
                    "score": float(row["score"]),
                }
                for row in cur.fetchall()
            ]


def reset_documents(dsn: str, tenant_id: UUID) -> None:
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM documents WHERE tenant_id = %s", (tenant_id,))


def insert_documents(dsn: str, tenant_id: UUID, docs: list[dict[str, Any]]) -> None:
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        for doc in docs:
            vec = "[" + ",".join(str(value) for value in doc["embedding"]) + "]"
            cur.execute(
                """
                INSERT INTO documents (tenant_id, content, embedding, metadata)
                VALUES (%s, %s, %s::vector, %s)
                """,
                (tenant_id, doc["content"], vec, Jsonb(doc["metadata"])),
            )

