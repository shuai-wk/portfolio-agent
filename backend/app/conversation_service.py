import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from itertools import chain
from typing import Any
from uuid import UUID, uuid4

from .agent import Agent
from .context import ContextPlan, Row, count_tokens
from .memory import MemoryService
from .summary import Summarizer, recent_count
from .tenant_store import RequestConflict, TenantStore

logger = logging.getLogger(__name__)


@dataclass
class Turn:
    user: Row
    history: list[Row]
    summary: Row | None
    compressed: list[Row]
    fallback: bool
    stats: Row = field(default_factory=dict)


class ConversationService:
    def __init__(
        self,
        agent: Agent,
        store: TenantStore,
        memory: MemoryService | None = None,
        *,
        background: bool = True,
    ) -> None:
        self.agent = agent
        self.store = store
        self.background = background
        self.memory = memory or MemoryService(
            agent.memory_llm, agent.embedder, store, budget=agent.context.budget
        )
        self.summarizer = Summarizer(agent.memory_llm, agent.context.budget)

    def create_conversation(
        self,
        visitor_id: UUID,
        *,
        title: str,
    ) -> dict[str, Any]:
        return self.store.create_conversation(visitor_id, title=title)

    def list_conversations(self, visitor_id: UUID) -> list[dict[str, Any]]:
        return self.store.list_conversations(visitor_id)

    def list_messages(
        self,
        visitor_id: UUID,
        conversation_id: UUID,
    ) -> list[dict[str, Any]]:
        self._require_conversation(visitor_id, conversation_id)
        return self.store.list_messages(conversation_id, visitor_id)

    @contextmanager
    def _request(
        self, visitor_id: UUID, conversation_id: UUID, question: str, key: str | None
    ) -> Iterator[Row | None]:
        self._require_conversation(visitor_id, conversation_id)
        self.agent.context.required(question)
        if key is None:
            yield None
            return
        if not key.strip() or key.endswith(":assistant"):
            raise RequestConflict("请使用有效的消息编号。")
        with self.store.request_lock(conversation_id, key):
            user, answer = self.store.find_turn(conversation_id, visitor_id, key)
            if user and (user["role"] != "user" or user["content"] != question):
                raise RequestConflict("该消息编号已用于其他问题。")
            if answer is None:
                yield None
                return
            if not user or answer["role"] != "assistant":
                raise RequestConflict("该消息编号已使用。")
            yield {
                "conversation_id": conversation_id,
                "user_message_id": user["id"],
                "assistant_message_id": answer["id"],
                "answer": answer["content"],
                "sources": answer["metadata"].get("sources", []),
                "context": answer["metadata"].get("context"),
            }

    def _prepare(
        self, visitor_id: UUID, conversation_id: UUID, question: str, client_message_id: str | None
    ) -> Turn:
        summary, history = self.store.load_context_history(conversation_id, visitor_id)
        user = self.store.append_message(
            conversation_id,
            visitor_id,
            role="user",
            content=question,
            client_message_id=client_message_id,
            token_count=count_tokens(question),
        )
        compressed: list[Row] = []
        fallback = False
        if client_message_id:
            history = [m for m in history if m["id"] != user["id"]]
        if self.background:
            # A lagging worker must not block generation or cause an unbounded prompt.
            return Turn(user, history[-10:], summary, history[:-10], False)
        keep = recent_count(history, self.agent.context.budget)
        if keep < len(history):
            compressed, history = history[:-keep], history[-keep:]
            text, fallback = self.summarizer.compress(summary, compressed)
            candidate = {
                "content": text,
                "from_message_id": summary["from_message_id"] if summary else compressed[0]["id"],
                "to_message_id": compressed[-1]["id"],
                "version": summary["version"] + 1 if summary else 1,
            }
            try:
                saved = self.store.save_summary(conversation_id, visitor_id, candidate)
            except Exception as exc:
                logger.warning("Summary persistence failed (%s)", type(exc).__name__)
                saved = None
            # A concurrent request may already have committed this version.
            summary = saved or {**candidate, "id": "transient"}
            fallback = fallback or not saved
        return Turn(user, history, summary, compressed, fallback)

    def _record(self, visitor_id: UUID, turn: Turn, plan: ContextPlan) -> None:
        request_id = str(uuid4())
        plan.fallback = turn.fallback
        question = next(item for item in plan.included if item["kind"] == "question")
        question["id"] = str(turn.user["id"])
        reason = "pending_summary" if self.background else "summarized"
        plan.dropped.extend(
            {"kind": "history", "id": str(m["id"]), "reason": reason} for m in turn.compressed
        )
        turn.stats.update(plan.stats())
        try:
            self.store.save_context_trace(
                turn.user["conversation_id"], visitor_id, request_id, plan
            )
            turn.stats["request_id"] = request_id
        except Exception as exc:
            logger.warning("Context trace unavailable (%s)", type(exc).__name__)

    def _finish(
        self,
        visitor_id: UUID,
        turn: Turn,
        answer: str,
        sources: list[Row],
    ) -> Row:
        user = turn.user
        client_id = user["client_message_id"]
        assistant = self.store.append_message(
            user["conversation_id"],
            visitor_id,
            role="assistant",
            content=answer,
            client_message_id=f"{client_id}:assistant" if client_id else None,
            token_count=count_tokens(answer),
            metadata={"sources": sources, "context": turn.stats},
            job_source_id=user["id"] if self.background else None,
        )
        if not self.background:
            self.memory.remember(visitor_id, user["id"], user["content"])
        return assistant

    def ask(
        self,
        visitor_id: UUID,
        conversation_id: UUID,
        *,
        question: str,
        client_message_id: str | None = None,
    ) -> dict[str, Any]:
        with self._request(visitor_id, conversation_id, question, client_message_id) as replay:
            if replay is not None:
                return replay
            return self._ask(visitor_id, conversation_id, question, client_message_id)

    def _ask(
        self, visitor_id: UUID, conversation_id: UUID, question: str, client_message_id: str | None
    ) -> Row:
        turn = self._prepare(visitor_id, conversation_id, question, client_message_id)
        result = self.agent.invoke(
            question,
            history=turn.history,
            recall=partial(self.memory.recall, visitor_id),
            summary=turn.summary,
            record=partial(self._record, visitor_id, turn),
        )
        assistant_message = self._finish(visitor_id, turn, result["answer"], result["sources"])
        return {
            "conversation_id": conversation_id,
            "user_message_id": turn.user["id"],
            "context": turn.stats,
            "assistant_message_id": assistant_message["id"],
            "answer": result["answer"],
            "sources": result["sources"],
        }

    def stream(
        self,
        visitor_id: UUID,
        conversation_id: UUID,
        *,
        question: str,
        client_message_id: str | None = None,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        def events() -> Iterator[tuple[str, dict[str, Any]]]:
            with self._request(visitor_id, conversation_id, question, client_message_id) as replay:
                if replay is not None:
                    yield "sources", {"sources": replay["sources"]}
                    yield "token", {"token": replay["answer"]}
                    yield (
                        "done",
                        {k: str(v) if isinstance(v, UUID) else v for k, v in replay.items()},
                    )
                    return
                turn = self._prepare(visitor_id, conversation_id, question, client_message_id)
                yield from generate(turn)

        def generate(turn: Turn) -> Iterator[tuple[str, dict[str, Any]]]:
            sources: list[dict[str, Any]] = []
            for event, data in self.agent.stream(
                question,
                history=turn.history,
                recall=partial(self.memory.recall, visitor_id),
                summary=turn.summary,
                record=partial(self._record, visitor_id, turn),
            ):
                if event == "sources":
                    sources = data.get("sources", [])
                if event == "done":
                    assistant_message = self._finish(visitor_id, turn, data["answer"], sources)
                    data = {
                        **data,
                        "conversation_id": str(conversation_id),
                        "user_message_id": str(turn.user["id"]),
                        "context": turn.stats,
                        "assistant_message_id": str(assistant_message["id"]),
                    }
                yield event, data

        # Perform ownership and idempotency checks before committing HTTP headers.
        iterator = events()
        return chain([next(iterator)], iterator)

    def _require_conversation(
        self,
        visitor_id: UUID,
        conversation_id: UUID,
    ) -> dict[str, Any]:
        conversation = self.store.get_conversation(conversation_id, visitor_id)
        if conversation is None:
            raise LookupError("conversation not found")
        return conversation
