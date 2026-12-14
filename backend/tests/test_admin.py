from collections.abc import Iterator
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.admin import admin_cache, admin_embedder
from app.config import Settings, get_settings
from app.dependencies import get_tenant_store
from app.main import app
from app.tenant_store import TenantStore

VISITOR, MEMORY, CONVERSATION, REQUEST = (uuid4() for _ in range(4))
BASE = f"/api/admin/visitors/{VISITOR}"
SESSION = "/api/admin/session"
LOGIN = {"password": "test-password"}


@pytest.fixture
def console() -> Iterator[tuple[TestClient, Mock, Settings]]:
    settings = Settings(_env_file=None, admin_password=LOGIN["password"], cookie_secure=False)
    sessions: dict[str, str] = {}
    cache = Mock()
    cache.incr.return_value = 1
    cache.set.side_effect = lambda key, value, ex: sessions.update({key: value})
    cache.exists.side_effect = lambda key: key in sessions
    cache.delete.side_effect = lambda key: sessions.pop(key, None)
    store = Mock(spec=TenantStore)
    store.admin_visitors.return_value = [{"id": VISITOR}]
    store.admin_overview.return_value = {"events": [], "traces": []}
    store.list_memories_for_admin.return_value = [{"id": MEMORY, "dedupe_key": "style"}]
    store.get_context_trace.return_value = {"context_snapshot": "private"}
    store.admin_change.return_value = 1
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_tenant_store] = lambda: store
    app.dependency_overrides[admin_cache] = lambda: cache
    app.dependency_overrides[admin_embedder] = lambda: Mock(embed=lambda _: [0.5])
    try:
        with TestClient(app) as client:
            yield client, store, settings
    finally:
        app.dependency_overrides.clear()


def test_session(console: tuple[TestClient, Mock, Settings]) -> None:
    client, store, settings = console
    client.cookies.set("portfolio_visitor", "anonymous")
    assert client.get("/api/admin/visitors").status_code == 401
    assert client.get(BASE).status_code == 401
    assert client.get(f"{BASE}/traces/{CONVERSATION}/{REQUEST}").status_code == 401
    assert client.patch(f"{BASE}/memories/{MEMORY}", json={"value": "清晰"}).status_code == 401
    assert client.delete(f"{BASE}/memories/{MEMORY}").status_code == 401
    assert client.delete(f"{BASE}/memories").status_code == 401
    assert not store.mock_calls
    assert client.post(SESSION, json={"password": "invalid"}).status_code == 401
    result = client.post(SESSION, json=LOGIN)
    assert result.status_code == 204
    assert "HttpOnly" in result.headers["set-cookie"]
    assert client.get("/api/admin/visitors").json() == [{"id": str(VISITOR)}]
    token = client.cookies["portfolio_admin"]
    assert client.delete(SESSION).status_code == 204
    client.cookies.set("portfolio_admin", token)
    assert client.get(BASE).status_code == 401
    settings.admin_password = ""
    assert client.post(SESSION, json=LOGIN).status_code == 503


def test_admin_password_rotation_and_throttle(console: tuple[TestClient, Mock, Settings]) -> None:
    client, _, settings = console
    assert client.post(SESSION, json=LOGIN).status_code == 204
    settings.admin_password = "rotated"
    assert client.get(BASE).status_code == 401
    app.dependency_overrides[admin_cache]().incr.return_value = 11
    assert client.post(SESSION, json=LOGIN).status_code == 429


def test_memory_and_trace_scope(console: tuple[TestClient, Mock, Settings]) -> None:
    client, store, _ = console
    client.post(SESSION, json=LOGIN)
    assert client.get(BASE).json()["memories"][0]["id"] == str(MEMORY)
    trace = f"{BASE}/traces/{CONVERSATION}/{REQUEST}"
    assert client.get(trace).json()["context_snapshot"] == "private"
    store.get_context_trace.assert_called_once_with(CONVERSATION, VISITOR, str(REQUEST))
    store.get_context_trace.return_value = None
    assert client.get(trace).status_code == 404
    path = f"{BASE}/memories/{MEMORY}"
    assert client.patch(path, json={"value": "test@example.com"}).status_code == 422
    assert client.patch(f"{BASE}/memories/{uuid4()}", json={"value": "简洁"}).status_code == 404
    assert client.patch(path, json={"value": "简洁"}).status_code == 200
    args = store.admin_change.call_args.args
    assert args[:2] == (VISITOR, MEMORY)
    assert args[2].content == "回答风格：简洁" and args[3] == [0.5]
    assert client.delete(path).json() == {"changed": 1}
    store.admin_change.assert_called_with(VISITOR, MEMORY)
    assert client.delete(f"{BASE}/memories").json() == {"changed": 1}
    store.admin_change.assert_called_with(VISITOR)
    store.admin_change.return_value = 0
    assert client.delete(path).status_code == 404
