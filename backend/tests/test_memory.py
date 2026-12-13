import json
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest

from app.llm import LangfuseLLM, OpenAICompatibleLLM
from app.memory import MemoryFact, MemoryService, decide_update, extract_facts, rank_memories

FACT = {"key": "style", "value": "简洁", "confidence": 0.95, "importance": 0.7}


def test_extraction_trace_omits_raw_data_and_disables_sdk_retries(fake_tracer) -> None:
    with patch("app.llm.OpenAI") as client:
        extractor = OpenAICompatibleLLM("http://test", "test", "mock", for_memory=True)
        client.return_value.with_options.assert_called_once_with(timeout=12.0, max_retries=0)
        result = extractor.client.chat.completions.create.return_value
        result.choices[0].message.content = '{"memories":[]}'
        wrapped = LangfuseLLM(extractor, fake_tracer, for_memory=True)
        assert wrapped.invoke("访客消息") == '{"memories":[]}'
    trace = fake_tracer.generations[0]
    assert trace.name == "memory.extract"
    assert trace.input == {"length": 4}
    assert trace.output == {"length": 15}


def test_only_extracts_grounded_confident_fields() -> None:
    payload = {
        "memories": [
            FACT,
            {**FACT, "key": "role", "value": "架构师"},
            {**FACT, "key": "language", "value": "中文", "confidence": 0.3},
        ]
    }
    facts = extract_facts("我偏好简洁的中文回复", json.dumps(payload))
    assert len(facts) == 1
    assert facts[0].kind == "preference"
    assert facts[0].value == "简洁"
    fenced = "```json\n" + json.dumps(payload) + "\n```"
    assert extract_facts("我偏好简洁的中文回复", fenced) == facts


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        "[]",
        '{"memories": []} trailing',
        json.dumps({"memories": [{**FACT, "confidence": 2}]}),
        json.dumps({"memories": [{**FACT, "key": "phone"}]}),
        json.dumps({"memories": [{**FACT, "unexpected": "extra"}]}),
        json.dumps({"memories": [FACT] * 5}),
    ],
)
def test_bad_output_is_discarded(bad: str) -> None:
    assert extract_facts("我偏好简洁", bad) == []


def test_sensitive_turn_is_skipped_before_extraction() -> None:
    llm = Mock()
    store = Mock()
    service = MemoryService(llm, Mock(), store)
    service.remember(uuid4(), uuid4(), "我的邮箱是 test@example.org，我偏好简洁")
    llm.invoke.assert_not_called()
    store.save_memories.assert_not_called()


def test_update_policy_resists_replay_and_weak_conflicts() -> None:
    now = datetime.now(UTC)
    old = {
        "valid_from": now,
        "confidence": 0.95,
        "structured_value": {"value": "简洁"},
        "status": "active",
        "expires_at": now + timedelta(days=365),
    }
    later = now + timedelta(days=1)
    fact = MemoryFact(**FACT)
    assert decide_update(old, fact, now) == "ignore"
    assert decide_update(old, fact, later) == "merge"
    assert decide_update(old, fact.model_copy(update={"value": "简短"}), later) == "merge"
    changed = fact.model_copy(update={"value": "详细"})
    assert decide_update(old, changed, later) == "replace"
    weak = changed.model_copy(update={"confidence": 0.72})
    assert decide_update(old, weak, later) == "ignore"
    assert decide_update(old, weak, now + timedelta(days=300)) == "replace"
    deleted = {**old, "status": "deleted", "updated_at": later}
    assert decide_update(deleted, weak, later) == "ignore"
    assert decide_update(deleted, weak, later + timedelta(days=1)) == "create"


def test_semantic_merge_respects_negation_and_numeric_changes() -> None:
    now = datetime.now(UTC)
    old = {
        "valid_from": now - timedelta(days=1),
        "confidence": 0.95,
        "structured_value": {"value": "向量检索"},
        "status": "active",
        "expires_at": now + timedelta(days=365),
        "similarity": 0.95,
    }
    fact = MemoryFact(**{**FACT, "key": "focus", "value": "向量搜索"})
    assert decide_update(old, fact, now) == "merge"
    assert decide_update({**old, "similarity": 0.75}, fact, now) == "replace"
    for value in ("不关注向量检索", "向量检索 2.0"):
        assert decide_update(old, fact.model_copy(update={"value": value}), now) == "replace"


def test_ranking_is_bounded_and_favors_recent_relevant_reliable_memories() -> None:
    now = datetime.now(UTC)
    base = {
        "similarity": 0.8,
        "importance": 0.9,
        "confidence": 0.9,
        "valid_from": now,
        "dedupe_key": "role",
    }
    rows = [
        {**base, "id": "stale", "valid_from": now - timedelta(days=180)},
        {**base, "id": "weak", "confidence": 0.7, "importance": 0.1},
        {**base, "id": "new"},
        {**base, "id": "irrelevant", "similarity": 0.1},
        {**base, "id": "style", "similarity": 0.1, "dedupe_key": "style"},
    ]
    ranked = rank_memories(rows, now)
    assert [r["id"] for r in ranked] == ["style", "new", "stale", "weak"]
    assert len(rank_memories([base] * 20, now)) == 5
