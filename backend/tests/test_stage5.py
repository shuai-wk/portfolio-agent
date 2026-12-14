from collections.abc import Iterator
from unittest.mock import Mock, call
from uuid import uuid4

import pytest
from redis.exceptions import ConnectionError as CacheUnavailable

from app.cache import CachedEmbedder
from app.config import Settings
from app.gateway import ModelGateway, ModelUnavailable
from app.worker import Worker


def test_retry_schedule_and_empty_answer() -> None:
    primary, sleep = Mock(), Mock()
    primary.invoke.side_effect = [TimeoutError(), " ", "ok"]
    notices: list[str] = []
    gateway = ModelGateway(primary, retries=2, sleep=sleep)
    assert gateway.answer("hello", {}, notices) == "ok"
    assert notices == ["warning", "warning"]
    assert sleep.call_args_list == [call(0.25), call(0.5)]


def test_permanent_errors_are_never_retried_or_exposed() -> None:
    primary = Mock()
    primary.invoke.side_effect = ValueError("private error")
    with pytest.raises(ModelUnavailable) as exc:
        ModelGateway(primary, retries=3).invoke("question")
    assert "private" not in str(exc.value)
    primary.invoke.assert_called_once()


def test_sse_warns_before_first_token_and_does_not_restart_after_partial(make_agent) -> None:
    def interrupted() -> Iterator[str]:
        yield "first"
        raise TimeoutError()

    primary = Mock()
    primary.stream.side_effect = [TimeoutError(), interrupted()]
    agent = make_agent(ModelGateway(primary, retries=2, sleep=Mock()))
    events = list(agent.stream("question"))
    assert [name for name, _ in events][-3:] == ["warning", "token", "error"]
    assert primary.stream.call_count == 2
    assert all(event != "done" for event, _ in events)


def test_vector_cache_keys_are_tenant_scoped_and_exclude_plaintext() -> None:
    settings = Settings(_env_file=None, embedding_dim=2)
    inner, redis = Mock(), Mock()
    inner.embed.return_value = [0.25, 0.5]
    redis.get.side_effect = [None, None, b"[0.25,0.5]"]
    cache = CachedEmbedder(inner, settings, redis)
    query = "private query"
    assert cache.embed(query, is_query=True) == cache.embed(query, is_query=True)
    inner.embed.assert_called_once_with(query, is_query=True)
    assert query not in cache.key(query)
    redis.set.assert_called_once()
    assert redis.set.call_args.kwargs["ex"] == settings.embedding_cache_seconds
    redis.lock.return_value.release.assert_called_once()
    settings.default_tenant_id = uuid4()
    assert cache.key(query) != CachedEmbedder(inner, settings, redis).key(query)
    cache.embed("memory")
    assert redis.get.call_count == 3


def test_cache_unavailability_bypasses_cache_and_lock() -> None:
    inner, redis = Mock(), Mock()
    inner.embed.return_value = [1.0]
    redis.get.side_effect = CacheUnavailable()
    cache = CachedEmbedder(inner, Settings(_env_file=None), redis)
    assert cache.embed("question", is_query=True) == [1.0]
    redis.lock.assert_not_called()


def test_worker_does_not_lose_failed_extraction_or_log_source(fake_agent) -> None:
    store = Mock()
    worker = Worker(fake_agent, store)
    worker.jobs = Mock()
    task = {
        "attempts": 1,
        "id": 1,
        "visitor_id": uuid4(),
        "message_id": uuid4(),
        "kind": "memory",
        "content": "个人资料",
        "valid": True,
    }
    worker.jobs.claim.return_value = task
    fake_agent.memory_llm.invoke = Mock(side_effect=TimeoutError("private text"))
    assert worker.run_once()
    worker.jobs.finish.assert_called_once_with(task, "TimeoutError")
    store.save_memories.assert_not_called()
    fake_agent.memory_llm.invoke = Mock(return_value="invalid JSON")
    assert worker.run_once()
    worker.jobs.finish.assert_called_with(task, "ValidationError")
    fake_agent.memory_llm.invoke = Mock(return_value='{"memories":[]}')
    assert worker.run_once()
    worker.jobs.finish.assert_called_with(task)


@pytest.mark.parametrize("valid,attempts", [(False, 1), (True, 4)])
def test_expired_identity_and_exhausted_job_skip_models(fake_agent, valid, attempts) -> None:
    worker = Worker(fake_agent, Mock())
    worker.jobs = Mock()
    worker.jobs.claim.return_value = {"valid": valid, "attempts": attempts}
    assert worker.run_once()
    assert not fake_agent.llm.llm.calls
    worker.jobs.finish.assert_called_once()
