import json
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from app.dependencies import get_tenant_store, get_visitor
from app.main import app, get_agent
from app.memory import EXTRACTION_PROMPT, MemoryFact

TENANT_ID = UUID("00000000-0000-0000-0000-000000000001")
VISITOR_ID = UUID("10000000-0000-0000-0000-000000000001")


class FakeTenantStore:
    def __init__(self) -> None:
        self.conversations: dict[UUID, dict[str, Any]] = {}
        self.messages: dict[UUID, list[dict[str, Any]]] = {}
        self.memories: dict[UUID, dict[str, MemoryFact]] = {}
        self.source_ids: list[UUID] = []

    def save_memories(
        self, visitor_id: UUID, message_id: UUID, facts: list[tuple[MemoryFact, list[float]]]
    ) -> None:
        self.source_ids.append(message_id)
        for fact, _ in facts:
            self.memories.setdefault(visitor_id, {})[fact.key] = fact

    def recall_memories(self, visitor_id: UUID, vector: list[float]) -> list[str]:
        return [fact.content for fact in self.memories.get(visitor_id, {}).values()]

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
    messages = conversation_client.get(f"/api/conversations/{conversation_id}/messages").json()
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
    messages = conversation_client.get(f"/api/conversations/{conversation_id}/messages").json()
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


@pytest.mark.parametrize(
    ("write_path", "read_path"), [("ask", "ask/stream"), ("ask/stream", "ask")]
)
def test_memory_crosses_sessions_without_entering_sources(
    conversation_client, fake_agent, fake_store, fake_tracer, write_path, read_path
) -> None:
    prompts = fake_agent.llm.llm.calls

    def respond(prompt: str) -> str:
        if not prompt.startswith(EXTRACTION_PROMPT):
            prompts.append(prompt)
            return "mock answer"
        question = json.loads(prompt.removeprefix(EXTRACTION_PROMPT))
        if question == "我偏好简洁":
            return json.dumps(
                {
                    "memories": [
                        {"key": "style", "value": "简洁", "confidence": 0.9, "importance": 0.7}
                    ]
                }
            )
        return '{"memories":[]}'

    fake_agent.llm.llm.invoke = respond
    first = create_conversation(conversation_client)
    second = create_conversation(conversation_client)
    response = conversation_client.post(
        f"/api/conversations/{first}/{write_path}", json={"question": "我偏好简洁"}
    )
    assert response.status_code == 200
    assert fake_store.source_ids == [fake_store.messages[UUID(first)][0]["id"]]
    response = conversation_client.post(
        f"/api/conversations/{second}/{read_path}", json={"question": "项目有哪些？"}
    )
    assert response.status_code == 200
    assert "简洁" not in response.text
    prompt = prompts[-1]
    assert fake_tracer.generations[-2].input == {"length": len(prompt)}
    assert "回答风格：简洁" in prompt and "History:" not in prompt
    assert fake_agent.embedder.calls == ["我偏好简洁", "回答风格：简洁", "项目有哪些？"]
    assert "简洁" not in conversation_client.get(f"/api/conversations/{second}/messages").text
    app.dependency_overrides[get_visitor] = lambda: {"id": uuid4()}
    assert (
        conversation_client.post(
            f"/api/conversations/{second}/ask", json={"question": "项目有哪些？"}
        ).status_code
        == 404
    )


def test_memory_failures_do_not_break_answer(conversation_client, fake_agent, fake_store) -> None:
    session = create_conversation(conversation_client)
    fake_store.recall_memories = Mock(side_effect=RuntimeError("offline"))
    fake_agent.llm.llm.invoke = Mock(side_effect=TimeoutError())
    response = conversation_client.post(
        f"/api/conversations/{session}/ask/stream", json={"question": "失败测试"}
    )
    assert "event: done" in response.text
    assert "offline" not in response.text
    assert not fake_store.source_ids


def test_interrupted_answer_does_not_extract_memory(
    conversation_client, fake_agent, fake_store
) -> None:
    session = create_conversation(conversation_client)
    fake_agent.llm.llm.stream = Mock(side_effect=RuntimeError("unavailable"))
    extract = fake_agent.llm.llm.invoke = Mock()
    response = conversation_client.post(
        f"/api/conversations/{session}/ask/stream", json={"question": "失败测试"}
    )
    assert "event: error" in response.text
    extract.assert_not_called()
    assert not fake_store.source_ids
