import pytest

from app.schema import build_schema_statements


def test_schema_contains_memory_platform_tables() -> None:
    sql = "\n".join(build_schema_statements(256))

    for table in (
        "tenants",
        "visitors",
        "visitor_tokens",
        "conversations",
        "messages",
        "conversation_summaries",
        "memories",
        "memory_events",
        "context_traces",
        "admin_audit_logs",
        "documents",
    ):
        assert f"CREATE TABLE IF NOT EXISTS {table}" in sql
    assert "vector(256)" in sql
    assert "documents_tenant_id_fkey" in sql


def test_schema_rejects_invalid_embedding_dimension() -> None:
    with pytest.raises(ValueError, match="embedding_dim"):
        build_schema_statements(0)
