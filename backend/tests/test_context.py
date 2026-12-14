from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest

from app.context import ContextBuilder, ContextOverflow, count_tokens
from app.llm import SYSTEM_INSTRUCTION, LangfuseLLM, OpenAICompatibleLLM
from app.memory import MemoryService
from app.summary import Summarizer


def doc(index: int, content: str) -> dict[str, Any]:
    return {"id": index, "content": content, "metadata": {}, "score": 1.0}


def test_budget_includes_prompt_formatting_and_reserves_output() -> None:
    builder = ContextBuilder(window=1800, reserve=500)
    question = "请解释这个项目"
    result = builder.build(
        question,
        docs=[doc(1, "长文档🙂" * 800), doc(2, "低优先级" * 400)],
        history=[{"role": "user", "content": "刚才的问题"}],
        memories=[{"id": "m1", "content": "偏好简洁"}],
        summary={"id": "s1", "content": "之前的目标"},
    )
    assert result.budget == 1800 - 500 - 64
    assert result.used == count_tokens(result.prompt) <= result.budget
    assert result.truncated and result.docs
    assert all(x in result.prompt for x in [question, "刚才的问题", "偏好简洁", "之前的目标"])
    assert result.docs[0]["content"] in result.prompt
    assert result.docs[0]["content"].endswith("…")
    assert any(item["reason"] == "clipped" for item in result.dropped)
    assert "�" not in result.prompt


def test_duplicate_items_do_not_displace_distinct_evidence() -> None:
    result = ContextBuilder().build(
        "问题",
        docs=[doc(1, "A b"), doc(2, " a  B "), doc(3, "C")],
        history=[],
        memories=["偏好简洁", "偏好简洁"],
    )
    assert [item["id"] for item in result.docs] == [1, 3]
    assert result.prompt.count("偏好简洁") == 1
    assert [d["reason"] for d in result.dropped] == ["duplicate", "duplicate"]
    assert not result.truncated
    assert "[2] C" in result.prompt


def test_short_history_frees_budget_for_documents_and_question_stays_intact() -> None:
    builder = ContextBuilder(window=2100, reserve=300)
    result = builder.build("问题", docs=[doc(1, "a" * 1000)], history=[], memories=[])
    assert not result.truncated
    assert result.docs[0]["content"] == "a" * 1000
    with pytest.raises(ContextOverflow):
        builder.build("🙂" * 500, docs=[], history=[], memories=[])


def test_extraction_never_sends_an_over_budget_message() -> None:
    llm = Mock()
    MemoryService(llm, Mock(), Mock(), budget=1000).remember(uuid4(), uuid4(), "偏好" * 300)
    llm.invoke.assert_not_called()


def test_full_character_range_and_headers_obey_budget() -> None:
    for budget in range(512, 3200, 17):
        builder = ContextBuilder(window=budget + 128, reserve=64)
        plan = builder.build(
            "🧪",
            docs=[doc(1, "内容" * 200), doc(2, "更多")],
            history=[{"role": "assistant", "content": "abc" * 100}],
            memories=["回答语言：中文", "职业：工程师"],
            summary={"content": "摘要" * 100},
        )
        assert sum(item["tokens"] for item in plan.included) == plan.used <= plan.budget
        assert "职业" not in plan.prompt or "职业：工程师" in plan.prompt


def test_recent_history_wins_and_remains_chronological() -> None:
    history = [{"role": "user", "content": f"message {i} " + "x" * 500} for i in range(6)]
    result = ContextBuilder(window=2000, reserve=300).build(
        "现在", docs=[], history=history, memories=[]
    )
    assert "message 0 " not in result.prompt
    assert result.prompt.index("message 4 ") < result.prompt.index("message 5 ")
    assert result.truncated


@pytest.mark.parametrize("failure", [False, True])
def test_incremental_summary_is_bounded_and_falls_back(failure: bool) -> None:
    llm = Mock()
    if failure:
        llm.invoke.side_effect = TimeoutError
    else:
        llm.invoke.return_value = '{"summary":"用户咨询检索原理"}'
    previous = {"content": "上次摘要", "id": uuid4(), "version": 1}
    messages = [
        {"role": "user", "id": uuid4(), "content": f"新问题{i}" + "文" * 500} for i in range(6)
    ]
    text, fallback = Summarizer(llm, budget=1800).compress(previous, messages)
    assert fallback is failure
    prompt = llm.invoke.call_args.args[0]
    assert count_tokens(prompt) <= 1800
    assert "上次摘要" in prompt and "新问题5" in prompt
    assert 0 < count_tokens(text) <= 450
    if failure:
        assert "新问题5" in text
    else:
        assert text == "用户咨询检索原理"


def test_provider_usage_matches_each_call_and_empty_stream_frame(make_agent) -> None:
    with patch("app.llm.OpenAI"):
        model = OpenAICompatibleLLM("http://test", "test", "mock")
    agent = make_agent(LangfuseLLM(model))
    create = model.client.chat.completions.create
    create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="OK"))],
        usage=SimpleNamespace(prompt_tokens=110, completion_tokens=1, total_tokens=111),
    )
    plans = []
    agent.invoke("问题一", record=plans.append)
    messages = create.call_args.kwargs["messages"]
    assert messages[0] == {"role": "system", "content": SYSTEM_INSTRUCTION}
    assert messages[1]["role"] == "user"
    create.return_value = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="stream"))]),
        SimpleNamespace(choices=[], usage=SimpleNamespace(prompt_tokens=120, completion_tokens=2)),
    ]
    events = list(agent.stream("问题二", record=plans.append))
    assert events[-1][1]["answer"] == "stream"
    assert create.call_args.kwargs["stream_options"] == {"include_usage": True}
    assert plans[0].stats()["provider_usage"]["total_tokens"] == 111
    assert plans[1].stats()["provider_usage"] == {"prompt_tokens": 120, "completion_tokens": 2}
    assert model.usage is None
