from uuid import UUID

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
