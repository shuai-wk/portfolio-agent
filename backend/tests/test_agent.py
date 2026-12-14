from app.llm import MockLLM


def test_node_names(fake_agent) -> None:
    assert fake_agent.node_names() == ["retrieve", "build_context", "generate"]


def test_empty_document_search_keeps_visitor_context_separate(fake_agent, fake_repo) -> None:
    fake_repo.docs = []
    result = fake_agent.invoke("项目有哪些？", recall=lambda _: ["回答风格：简洁"])
    assert result["sources"] == []
    assert "回答风格：简洁" in result["prompt"]
    assert "回答风格" not in fake_agent.invoke("项目有哪些？")["prompt"]


def test_invoke_returns_answer_and_sources(fake_agent, fake_tracer) -> None:
    result = fake_agent.invoke("你的技术栈是什么？")

    assert result["answer"] == "mock answer"
    assert [source["id"] for source in result["sources"]] == [1, 2]
    assert result["sources"][0]["content"] == "doc one"
    assert len(fake_tracer.generations) == 1
    assert fake_tracer.generations[0].output == "mock answer"


def test_invoke_includes_conversation_history(fake_agent, fake_tracer) -> None:
    result = fake_agent.invoke(
        "第二问",
        history=[
            {"role": "user", "content": "第一问"},
            {"role": "assistant", "content": "第一答"},
        ],
    )

    assert result["answer"] == "mock answer"
    prompt = fake_tracer.generations[0].input["prompt"]
    assert "User: 第一问" in prompt
    assert "Assistant: 第一答" in prompt


def test_mock_llm_reads_question_after_history() -> None:
    answer = MockLLM().invoke(
        "History:\nUser: 第一问\nAssistant: 第一答\n\nQuestion: 第二问\nContexts:\n"
    )

    assert "「第二问」" in answer

