"""Opt-in live chat verification with synthetic data. Consumes provider credits."""

import os
import subprocess
import sys
import time
from uuid import UUID, uuid4

import psycopg

from app.cache import CachedEmbedder
from app.config import get_settings
from app.conversation_service import ConversationService
from app.db import insert_documents
from app.gateway import ModelGateway
from app.llm import OpenAICompatibleLLM
from app.main import build_agent
from app.tenant_store import RequestConflict, TenantStore


class VerificationFailure(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationFailure(message)


def wait_for_jobs(dsn: str, tenant: UUID, count: int) -> None:
    deadline = time.monotonic() + 100
    with psycopg.connect(dsn, autocommit=True) as conn:
        while time.monotonic() < deadline:
            jobs = conn.execute(
                "SELECT state, attempts, kind FROM background_jobs WHERE tenant_id = %s",
                (tenant,),
            ).fetchall()
            require(len(jobs) == count, "Incorrect job count")
            require(not any(row[0] == "failed" for row in jobs), "Worker exhausted retries")
            if all(row[0] == "done" for row in jobs):
                require(
                    all(row[1] < 3 for row in jobs if row[2] == "summary"),
                    "Unable to verify model summary",
                )
                return
            time.sleep(0.4)
    raise VerificationFailure("Worker deadline exceeded")


def main() -> None:
    tenant = uuid4()
    settings = get_settings().model_copy(
        update={
            "default_tenant_id": tenant,
            "llm_fallback_model": "",
        }
    )
    agent = build_agent(settings)
    for model in (agent.llm, agent.memory_llm):
        require(
            isinstance(model, ModelGateway)
            and model.fallback is None
            and isinstance(getattr(model.primary, "llm", None), OpenAICompatibleLLM),
            "Real chat client required",
        )
    store = TenantStore(settings.database_url, tenant)
    service = ConversationService(agent, store)
    worker = None
    question = "我一直偏好简洁的回答。蓝桉项目用什么数据库保存资料？请用一句话回答。"
    followup = "蓝桉项目用哪个扩展进行向量检索？只说扩展名。"
    print(f"Live model: {settings.llm_model}", flush=True)
    with psycopg.connect(settings.database_url) as conn:
        conn.execute(
            "INSERT INTO tenants (id, slug, name) VALUES (%s, %s, 'Live verification')",
            (tenant, f"live-check-{tenant}"),
        )
    try:
        text = "合成演示项目「蓝桉」使用 PostgreSQL 保存资料，使用 pgvector 进行向量检索。"
        insert_documents(
            settings.database_url,
            tenant,
            [
                {"content": text, "embedding": agent.embedder.embed(text), "metadata": {}},
            ],
        )
        visitor = store.create_visitor()["id"]
        first = store.create_conversation(visitor)["id"]
        result = service.ask(visitor, first, question=question, client_message_id="one")
        require("postgresql" in result["answer"].lower(), "Missing database evidence")
        print("Chat OK, provider usage:", result["context"]["provider_usage"], flush=True)
        if isinstance(agent.embedder, CachedEmbedder):
            require(bool(agent.embedder.redis.exists(agent.embedder.key(question))), "Cache miss")
            require(bool(agent.embedder.embed(question, is_query=True)), "Cache read failed")
            print("Redis query cache OK")
        require(not store.list_memories_for_admin(visitor), "Unexpected synchronous memory")
        replay = service.ask(visitor, first, question=question, client_message_id="one")
        require(
            replay == result and len(store.list_messages(first, visitor)) == 2, "Duplicate delivery"
        )
        with store.request_lock(first, "busy"):
            try:
                service.ask(visitor, first, question=question, client_message_id="busy")
            except RequestConflict:
                pass
            else:
                raise VerificationFailure("Concurrent request was not blocked")
        print("Idempotent replay and in-flight conflict OK", flush=True)
        # Isolate the consumer from the normal deployment tenant and its documents.
        worker = subprocess.Popen(
            [sys.executable, "-m", "app.worker"],
            env={**os.environ, "DEFAULT_TENANT_ID": str(tenant), "LLM_FALLBACK_MODEL": "off"},
        )
        wait_for_jobs(settings.database_url, tenant, 2)
        memories = store.list_memories_for_admin(visitor)
        require(any("简洁" in m["content"] for m in memories), "Preference not extracted")
        print("Preference extraction OK", flush=True)

        second = store.create_conversation(visitor)["id"]
        # Seed synthetic history so one streaming turn exercises rolling summarization.
        for index in range(12):
            store.append_message(
                second,
                visitor,
                role="user",
                content=f"调研笔记 {index + 1}：蓝桉项目的向量检索是本次调研主题。",
            )
        events = list(service.stream(visitor, second, question=followup, client_message_id="two"))
        require(events[-1][0] == "done", "Chat stream did not finish")
        done = events[-1][1]
        tokens = "".join(data["token"] for name, data in events if name == "token")
        require(
            tokens == done["answer"] and "pgvector" in tokens.lower(), "Missing stream evidence"
        )
        print("Stream OK, provider usage:", done["context"]["provider_usage"], flush=True)
        trace = store.get_context_trace(second, visitor, done["context"]["request_id"])
        require(trace is not None, "Context trace unavailable")
        require("简洁" in trace["context_snapshot"], "Missing cross-session preference")
        require(any(name == "context_truncated" for name, _ in events), "Missing truncation event")
        replay_events = list(
            service.stream(visitor, second, question=followup, client_message_id="two")
        )
        require(replay_events[-1][1] == done, "Stream replay mismatch")
        wait_for_jobs(settings.database_url, tenant, 4)
        summary, _ = store.load_context_history(second, visitor)
        require(
            bool(summary and "向量" in summary["content"] and not trace["fallback_used"]),
            "No model-generated summary",
        )
        print("4 jobs done, stream replay, cross-session recall, model summary and trace OK")
    finally:
        if worker is not None:
            worker.terminate()
            worker.wait(timeout=10)
        with psycopg.connect(settings.database_url) as conn:
            conn.execute("DELETE FROM tenants WHERE id = %s", (tenant,))
        if isinstance(agent.embedder, CachedEmbedder):
            agent.embedder.redis.delete(agent.embedder.key(question), agent.embedder.key(followup))


if __name__ == "__main__":
    try:
        main()
    except VerificationFailure as exc:
        sys.exit(str(exc))
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        sys.exit(f"Live check failed: {type(exc).__name__}, status={status}")
