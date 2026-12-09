from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from app.dependencies import get_tenant_store, get_visitor
from app.main import app, get_agent

TENANT_ID = UUID("00000000-0000-0000-0000-000000000001")
VISITOR_ID = UUID("10000000-0000-0000-0000-000000000001")


class FakeTenantStore:
    def __init__(self) -> None:
        self.conversations: dict[UUID, dict[str, Any]] = {}
        self.messages: dict[UUID, list[dict[str, Any]]] = {}

    def create_conversation(self, visitor_id: UUID, *, title: str) -> dict:
        now = datetime.now(UTC)
        conversation_id = uuid4()
        conversation = {
            "id": conversation_id,
            "tenant_id": TENANT_ID,
            "visitor_id": visitor_id,
            "title": title,
            "status": "active",
            "metadata": {},
            "created_at": now,
            "updated_at": now,
            "last_message_at": None,
            "expires_at": now + timedelta(days=90),
        }
        self.conversations[conversation_id] = conversation
        self.messages[conversation_id] = []
        return conversation

    def list_conversations(self, visitor_id: UUID) -> list[dict]:
        return [
            conversation
            for conversation in self.conversations.values()
            if conversation["visitor_id"] == visitor_id
        ]

    def get_conversation(self, conversation_id: UUID, visitor_id: UUID) -> dict | None:
        conversation = self.conversations.get(conversation_id)
        if conversation is None or conversation["visitor_id"] != visitor_id:
            return None
        return conversation

    def list_messages(self, conversation_id: UUID, visitor_id: UUID) -> list[dict]:
        if self.get_conversation(conversation_id, visitor_id) is None:
            return []
        return list(self.messages[conversation_id])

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
    ) -> dict:
        if self.get_conversation(conversation_id, visitor_id) is None:
            raise LookupError("conversation not found")
        message = {
            "id": uuid4(),
            "tenant_id": TENANT_ID,
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "token_count": token_count,
            "client_message_id": client_message_id,
            "metadata": metadata or {},
            "created_at": datetime.now(UTC),
        }
        self.messages[conversation_id].append(message)
        return message


@pytest.fixture
def fake_store() -> FakeTenantStore:
    return FakeTenantStore()


@pytest.fixture
def conversation_client(fake_agent, fake_store: FakeTenantStore):
    app.dependency_overrides[get_agent] = lambda: fake_agent
    app.dependency_overrides[get_tenant_store] = lambda: fake_store
    app.dependency_overrides[get_visitor] = lambda: {"id": VISITOR_ID}
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def create_conversation(client: TestClient) -> str:
    response = client.post("/api/conversations", json={"title": "测试会话"})
    assert response.status_code == 200
    return response.json()["id"]


def test_create_and_list_conversations(conversation_client) -> None:
    conversation_id = create_conversation(conversation_client)

    response = conversation_client.get("/api/conversations")

    assert response.status_code == 200
    assert [item["id"] for item in response.json()] == [conversation_id]


def test_conversation_ask_persists_history(conversation_client) -> None:
    conversation_id = create_conversation(conversation_client)

    first = conversation_client.post(
        f"/api/conversations/{conversation_id}/ask",
        json={"question": "第一问"},
    )
    second = conversation_client.post(
        f"/api/conversations/{conversation_id}/ask",
        json={"question": "第二问"},
    )

    assert first.status_code == 200
    assert second.status_code == 200
    messages = conversation_client.get(
        f"/api/conversations/{conversation_id}/messages"
    ).json()
    assert [message["role"] for message in messages] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]


def test_conversation_stream_persists_messages(conversation_client) -> None:
    conversation_id = create_conversation(conversation_client)

    response = conversation_client.post(
        f"/api/conversations/{conversation_id}/ask/stream",
        json={"question": "流式问题"},
    )

    assert response.status_code == 200
    assert "event: done" in response.text
    messages = conversation_client.get(
        f"/api/conversations/{conversation_id}/messages"
    ).json()
    assert [(message["role"], message["content"]) for message in messages] == [
        ("user", "流式问题"),
        ("assistant", "mock answer"),
    ]


def test_missing_conversation_returns_404(conversation_client) -> None:
    response = conversation_client.post(
        f"/api/conversations/{uuid4()}/ask",
        json={"question": "不存在"},
    )

    assert response.status_code == 404
