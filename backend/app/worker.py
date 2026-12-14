"""Tenant-scoped PostgreSQL outbox consumer for memory and summary work."""

import logging
import time
from uuid import UUID

import psycopg
from psycopg.rows import dict_row

from .agent import Agent
from .config import get_settings
from .context import Row
from .dependencies import get_tenant_store
from .main import build_agent
from .memory import MemoryService
from .summary import Summarizer, recent_count
from .tenant_store import TenantStore

logger = logging.getLogger(__name__)
MAX_ATTEMPTS = 3


class JobQueue:
    def __init__(self, dsn: str, tenant_id: UUID) -> None:
        self.dsn = dsn
        self.tenant_id = tenant_id

    def claim(self) -> Row | None:
        # Never hold the claim transaction open while calling a model.
        with psycopg.connect(self.dsn, row_factory=dict_row) as conn:
            return conn.execute(
                """
                WITH candidate AS (
                    SELECT id FROM background_jobs
                    WHERE tenant_id = %s AND state IN ('pending', 'running')
                        AND available_at <= now()
                    ORDER BY available_at, id FOR UPDATE SKIP LOCKED LIMIT 1
                )
                UPDATE background_jobs j
                SET state = 'running', attempts = j.attempts + 1, updated_at = now(),
                    available_at = now() + interval '5 minutes'
                FROM candidate, messages m, conversations c, visitors v
                WHERE j.id = candidate.id AND j.tenant_id = %s
                    AND m.tenant_id = j.tenant_id AND m.id = j.message_id
                    AND c.tenant_id = j.tenant_id AND c.id = m.conversation_id
                    AND v.tenant_id = j.tenant_id AND v.id = c.visitor_id
                RETURNING j.id, j.attempts, j.kind, j.message_id, c.visitor_id,
                    m.conversation_id, m.content,
                    (m.role = 'user' AND c.expires_at > now() AND v.expires_at > now()) AS valid
                """,
                (self.tenant_id, self.tenant_id),
            ).fetchone()

    def finish(self, job: Row, error: str | None = None) -> None:
        state = "done"
        if error:
            state = "failed" if job["attempts"] >= MAX_ATTEMPTS else "pending"
        with psycopg.connect(self.dsn) as conn:
            conn.execute(
                """
                UPDATE background_jobs SET state = %s, last_error = %s, updated_at = now(),
                    available_at = now() + make_interval(secs => %s)
                WHERE tenant_id = %s AND id = %s AND attempts = %s AND state = 'running'
                """,
                (
                    state,
                    error,
                    2 ** min(job["attempts"], MAX_ATTEMPTS),
                    self.tenant_id,
                    job["id"],
                    job["attempts"],
                ),
            )


class Worker:
    def __init__(self, agent: Agent, store: TenantStore) -> None:
        self.jobs = JobQueue(store.dsn, store.tenant_id)
        self.store = store
        self.budget = agent.context.budget
        self.memory = MemoryService(agent.memory_llm, agent.embedder, store, budget=self.budget)
        self.summarizer = Summarizer(agent.memory_llm, self.budget)

    def _summarize(self, conversation: UUID, visitor: UUID, attempts: int) -> None:
        previous, history = self.store.load_context_history(conversation, visitor)
        keep = recent_count(history, self.budget)
        if keep == len(history):
            return
        older = history[:-keep]
        text, fallback = self.summarizer.compress(previous, older)
        if fallback:
            if attempts < MAX_ATTEMPTS:
                raise ValueError("summary unavailable")
            logger.warning("Summary model unavailable, saving bounded excerpts")
        self.store.save_summary(
            conversation,
            visitor,
            {
                "content": text,
                "from_message_id": previous["from_message_id"] if previous else older[0]["id"],
                "to_message_id": older[-1]["id"],
                "version": previous["version"] + 1 if previous else 1,
            },
        )

    def run_once(self) -> bool:
        job = self.jobs.claim()
        if not job:
            return False
        if job["attempts"] > MAX_ATTEMPTS:
            self.jobs.finish(job, "lease_expired")
            return True
        try:
            if job["valid"]:
                if job["kind"] == "memory":
                    self.memory.remember(
                        job["visitor_id"],
                        job["message_id"],
                        job["content"],
                        strict=True,
                    )
                else:
                    self._summarize(job["conversation_id"], job["visitor_id"], job["attempts"])
        except Exception as exc:
            logger.warning("Background job %s failed (%s)", job["id"], type(exc).__name__)
            self.jobs.finish(job, type(exc).__name__)
        else:
            self.jobs.finish(job)
        return True


def main() -> None:
    settings = get_settings()
    worker = Worker(build_agent(settings), get_tenant_store(settings))
    while True:
        try:
            if not worker.run_once():
                time.sleep(1)
        except psycopg.Error as exc:
            logger.warning("Queue unavailable (%s)", type(exc).__name__)
            time.sleep(3)


if __name__ == "__main__":
    main()
