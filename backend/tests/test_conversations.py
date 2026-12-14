import json
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.context import ContextBuilder, ContextPlan, Row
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
        self.summaries: dict[UUID, Row] = {}
        self.traces: dict[str, ContextPlan] = {}
        self.jobs: list[UUID] = []

    def request_lock(self, conversation_id: UUID, key: str) -> nullcontext[None]:
        return nullcontext()

    def find_turn(
        self, conversation_id: UUID, visitor_id: UUID, key: str
    ) -> tuple[Row | None, Row | None]:
        rows = {r["client_message_id"]: r for r in self.list_messages(conversation_id, visitor_id)}
        return rows.get(key), rows.get(key + ":assistant")

    def load_context_history(
        self,
        conversation_id: UUID,
        visitor_id: UUID,
    ) -> tuple[Row | None, list[Row]]:
        summary = self.summaries.get(conversation_id)
        rows = self.list_messages(conversation_id, visitor_id)
        if summary:
            through = [m["id"] for m in rows].index(summary["to_message_id"])
            rows = rows[through + 1 :]
        return summary, rows

    def save_summary(self, conversation_id: UUID, visitor_id: UUID, summary: Row) -> Row:
        self.summaries[conversation_id] = {"id": uuid4(), **summary}
        return self.summaries[conversation_id]

    def save_context_trace(
        self,
        conversation_id: UUID,
        visitor_id: UUID,
        request_id: str,
        plan: ContextPlan,
    ) -> None:
        self.traces[request_id] = plan

    def save_memories(
        self, visitor_id: UUID, message_id: UUID, facts: list[tuple[MemoryFact, list[float]]]
    ) -> None:
        self.source_ids.append(message_id)
        for fact, _ in facts:
            self.memories.setdefault(visitor_id, {})[fact.key] = fact

    def recall_memory_items(self, visitor_id: UUID, vector: list[float]) -> list[Row]:
        return [
            {"id": key, "content": fact.content}
            for key, fact in self.memories.get(visitor_id, {}).items()
        ]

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
        job_source_id: UUID | None = None,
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
        if job_source_id:
            self.jobs.append(job_source_id)
        return message


@pytest.fixture
def fake_store() -> FakeTenantStore:
    return FakeTenantStore()


@pytest.fixture
def conversation_client(fake_agent, fake_store: FakeTenantStore):
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, background_jobs=False)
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
    fake_store.recall_memory_items = Mock(side_effect=RuntimeError("offline"))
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


def test_summary_incremental_trace_and_private_replay(
    conversation_client, fake_agent, fake_store
) -> None:
    session = create_conversation(conversation_client)
    path = f"/api/conversations/{session}/ask"
    for index in range(6):
        response = conversation_client.post(path, json={"question": f"第{index}问"})
        stats = response.json()["context"]
        assert stats["tokens_used"] <= stats["token_budget"]
        assert stats["request_id"] in fake_store.traces
    assert not fake_store.summaries
    stream = conversation_client.post(path + "/stream", json={"question": "下一问"})
    done = json.loads(stream.text.split("event: done\ndata: ")[1])
    trace = fake_store.traces[done["context"]["request_id"]]
    assert trace.prompt == fake_agent.llm.llm.calls[-2]
    assert trace.fallback and "Summary:" in trace.prompt
    assert "context_snapshot" not in stream.text and "第0问" not in stream.text
    assert len([r for r in trace.dropped if r["reason"] == "summarized"]) == 6
    first = fake_store.summaries[UUID(session)]
    assert first["version"] == 1
    for index in range(3):
        response = conversation_client.post(path, json={"question": f"补充{index}"})
    current = fake_store.summaries[UUID(session)]
    assert current["version"] == 2
    assert current["from_message_id"] == first["from_message_id"]
    assert current["to_message_id"] != first["to_message_id"]
    assert all(m["token_count"] > 0 for m in fake_store.messages[UUID(session)])


@pytest.mark.parametrize("suffix", ["", "/stream"])
def test_oversized_question_rejected_before_persistence(
    conversation_client, fake_agent, fake_store, suffix
) -> None:
    session = create_conversation(conversation_client)
    fake_agent.context = ContextBuilder(window=1400, reserve=512)
    response = conversation_client.post(
        f"/api/conversations/{session}/ask{suffix}", json={"question": "长" * 500}
    )
    assert response.status_code == 422
    assert not fake_store.messages[UUID(session)]
    assert not fake_agent.embedder.calls


def test_failed_trace_does_not_leak_or_invent_a_replay_id(conversation_client, fake_store) -> None:
    session = create_conversation(conversation_client)
    fake_store.save_context_trace = Mock(side_effect=RuntimeError("sensitive error details"))
    result = conversation_client.post(
        f"/api/conversations/{session}/ask", json={"question": "最近的项目"}
    )
    assert result.status_code == 200
    assert result.json()["context"]["request_id"] is None
    assert "sensitive error" not in result.text


@pytest.mark.parametrize("suffix", ["", "/stream"])
def test_async_idempotent_replay_and_conflict(
    conversation_client, fake_agent, fake_store, suffix
) -> None:
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, background_jobs=True)
    session = create_conversation(conversation_client)
    path = f"/api/conversations/{session}/ask"
    payload = {"question": "资料", "client_message_id": "request-1"}
    initial = conversation_client.post(path + suffix, json=payload)
    assert initial.status_code == 200
    for route in [path, path + "/stream"]:
        replay = conversation_client.post(route, json=payload)
        assert replay.status_code == 200
        assert "mock answer" in replay.text
        conflict = conversation_client.post(route, json={**payload, "question": "不同问题"})
        assert conflict.status_code == 409
    assert len(fake_store.messages[UUID(session)]) == 2
    assert len(fake_store.jobs) == len(fake_store.traces) == 1
    assert len(fake_agent.llm.llm.calls) == 1
    assert not fake_store.source_ids
