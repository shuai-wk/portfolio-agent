from uuid import UUID

from app import db


class FakeCursor:
    def __init__(self) -> None:
        self.query = ""
        self.params = ()

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        return None

    def execute(self, query: str, params: tuple) -> None:
        self.query = query
        self.params = params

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


def test_vector_search_is_scoped_to_tenant(monkeypatch) -> None:
    cursor = FakeCursor()
    connection = FakeConnection(cursor)
    monkeypatch.setattr(db.psycopg, "connect", lambda *args, **kwargs: connection)
    tenant_id = UUID("00000000-0000-0000-0000-000000000001")

    db.PgVectorRepo("postgresql://test", tenant_id=tenant_id).search([0.1, 0.2])

    assert "WHERE tenant_id = %s" in cursor.query
    assert cursor.params[1] == tenant_id


def test_vector_search_keeps_evaluation_table_compatibility(monkeypatch) -> None:
    cursor = FakeCursor()
    connection = FakeConnection(cursor)
    monkeypatch.setattr(db.psycopg, "connect", lambda *args, **kwargs: connection)

    db.PgVectorRepo("postgresql://test", table="eval_documents").search([0.1, 0.2])

    assert "WHERE tenant_id = %s" not in cursor.query
