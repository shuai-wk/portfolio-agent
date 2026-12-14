"""Deterministic failure and memory regression tests, without network calls."""

import json
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.agent import Agent
from app.context import count_tokens
from app.memory import MemoryFact, decide_update, extract_facts
from app.worker import MAX_ATTEMPTS, Worker


def test_extraction_keeps_last_grounded_preference_and_excludes_unrelated_fields() -> None:
    payload = [
        {"key": key, "value": value, "confidence": 0.95, "importance": 0.8}
        for key, value in [
            ("style", "详细"),
            ("style", "简洁"),
            ("role", "教师"),
            ("language", "中文"),
        ]
    ]
    facts = extract_facts(
        "以前偏好详细，现在想要简洁，请用中文。",
        json.dumps({"memories": payload}),
        strict=True,
    )
    assert {fact.key: fact.value for fact in facts} == {"style": "简洁", "language": "中文"}


@pytest.mark.parametrize("delay", [0, 1, 60, 3600])
def test_late_conflict_cannot_revert_newer_evidence(delay: int) -> None:
    now = datetime.now(UTC)
    row = {
        "status": "active",
        "structured_value": {"value": "简洁"},
        "valid_from": now,
        "expires_at": now + timedelta(days=30),
        "confidence": 0.8,
    }
    late = MemoryFact(key="style", value="详细", confidence=1.0, importance=1.0)
    assert decide_update(row, late, now - timedelta(seconds=delay)) == "ignore"


@pytest.mark.parametrize("recover", [True, False])
def test_long_history_survives_worker_timeout(fake_agent: Agent, recover: bool) -> None:
    store = Mock()
    history = [
        {
            "id": uuid4(),
            "role": "user" if i % 2 == 0 else "assistant",
            "content": f"轮次{i}：" + "向量检索" * 40,
        }
        for i in range(200)
    ]
    previous = {"content": "之前讨论过数据库", "version": 7, "from_message_id": uuid4()}
    store.load_context_history.return_value = previous, history
    worker = Worker(fake_agent, store)
    worker.jobs = Mock()
    job = {
        "attempts": 1,
        "id": 1,
        "visitor_id": uuid4(),
        "conversation_id": uuid4(),
        "kind": "summary",
        "valid": True,
    }
    worker.jobs.claim.side_effect = [job, {**job, "attempts": MAX_ATTEMPTS}]
    model = Mock()
    model.invoke.side_effect = [
        TimeoutError(),
        '{"summary":"恢复后的摘要"}' if recover else TimeoutError(),
    ]
    worker.summarizer.llm = model
    assert worker.run_once()
    store.save_summary.assert_not_called()
    worker.jobs.finish.assert_called_once_with(job, "ValueError")
    assert worker.run_once()
    worker.jobs.finish.assert_called_with({**job, "attempts": MAX_ATTEMPTS})
    store.save_summary.assert_called_once()
    saved = store.save_summary.call_args.args[2]
    assert saved["version"] == 8
    assert saved["from_message_id"] == previous["from_message_id"]
    assert saved["to_message_id"] == history[-7]["id"]
    assert count_tokens(saved["content"]) <= worker.summarizer.limit
    assert ("恢复后的摘要" if recover else "轮次193") in saved["content"]
    for invocation in model.invoke.call_args_list:
        assert count_tokens(invocation.args[0]) <= worker.summarizer.budget
        assert "轮次194" not in invocation.args[0]
