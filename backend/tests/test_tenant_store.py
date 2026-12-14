from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from app.memory import MemoryFact
from app.tenant_store import TenantStore


class FakeCursor:
    def __init__(self, rows: list[dict | None] | None = None) -> None:
        self.rows = rows or []
        self.executed: list[tuple[str, tuple]] = []

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        return None

    def execute(self, query: str, params: tuple) -> None:
        self.executed.append((query, params))

    def fetchone(self):
        return self.rows.pop(0) if self.rows else None

    def fetchall(self) -> list:
        return []


class FakeConnection:
    def __init__(self, cursor: FakeCursor) -> None:
        self.fake_cursor = cursor

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        return None

    def cursor(self) -> FakeCursor:
        return self.fake_cursor


def make_store(cursor: FakeCursor) -> TenantStore:
    connection = FakeConnection(cursor)
    return TenantStore(
        "postgresql://test",
        UUID("00000000-0000-0000-0000-000000000001"),
        connect=lambda *args, **kwargs: connection,
    )


def test_visitor_token_resolution_is_tenant_scoped() -> None:
    visitor_id = UUID("10000000-0000-0000-0000-000000000001")
    cursor = FakeCursor(
        [
            {
                "id": visitor_id,
                "tenant_id": UUID("00000000-0000-0000-0000-000000000001"),
                "metadata": {},
            }
        ]
    )
    store = make_store(cursor)

    visitor = store.resolve_visitor_token("token-hash")

    assert visitor is not None
    assert visitor["id"] == visitor_id
    assert "t.tenant_id = %s" in cursor.executed[0][0]
    assert cursor.executed[0][1][0] == store.tenant_id


def test_memory_delete_is_tenant_scoped_and_audited() -> None:
    memory_id = UUID("20000000-0000-0000-0000-000000000001")
    cursor = FakeCursor([{"id": memory_id}])
    store = make_store(cursor)

    deleted = store.soft_delete_memory(memory_id, actor_id="admin")

    assert deleted is True
    assert all(store.tenant_id in params for _, params in cursor.executed)
    assert "admin_audit_logs" in cursor.executed[-1][0]
    assert cursor.executed[-1][1][0] == store.tenant_id


def test_admin_reset_blocks_older_extraction_jobs() -> None:
    visitor = uuid4()
    cursor = FakeCursor([{"id": visitor}])
    store = make_store(cursor)
    assert store.admin_change(visitor) == 0
    assert any("memory_reset_at" in sql for sql, _ in cursor.executed)
    assert cursor.executed[-1][1] == (store.tenant_id, "memory.reset", "visitor", str(visitor))
    now = datetime.now(UTC)
    cursor.rows.append({"created_at": now - timedelta(seconds=1), "reset_at": now})
    cursor.executed.clear()
    fact = MemoryFact(key="style", value="详细", confidence=1.0, importance=0.7)
    store.save_memories(visitor, uuid4(), [(fact, [0.4])])
    assert len(cursor.executed) == 1
    assert "FOR UPDATE OF v" in cursor.executed[0][0]


def test_admin_change_ignores_unavailable_visitor() -> None:
    cursor = FakeCursor()
    store = make_store(cursor)
    visitor = uuid4()
    assert store.admin_change(visitor, uuid4()) is None
    assert len(cursor.executed) == 1
    assert cursor.executed[0][1] == (store.tenant_id, visitor)
