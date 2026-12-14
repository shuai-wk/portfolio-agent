import math
from collections import Counter
from collections.abc import Callable, Iterator
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from openai import OpenAIError

from .context import ContextBuilder, ContextPlan, Memory, Row
from .db import DocumentRepo
from .embeddings import Embedder
from .gateway import ModelGateway
from .llm import LLM, LangfuseLLM

type Recall = Callable[[list[float]], list[Memory]]
type Record = Callable[[ContextPlan], None]


def _tokenize(text: str) -> list[str]:
    normalized = text.lower()
    return [
        *(normalized[index : index + 2] for index in range(len(normalized) - 1)),
        *(normalized[index : index + 3] for index in range(len(normalized) - 2)),
    ]


def _bm25_scores(
    query: str,
    docs: list[dict[str, Any]],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    query_tokens = set(_tokenize(query))
    if not query_tokens or not docs:
        return [0.0] * len(docs)
    token_counts = [Counter(_tokenize(doc["content"])) for doc in docs]
    lengths = [sum(counts.values()) for counts in token_counts]
    average = sum(lengths) / len(lengths) or 1.0
    doc_freq = {
        token: sum(1 for counts in token_counts if counts[token] > 0) for token in query_tokens
    }
    total = len(docs)
    scores: list[float] = []
    for counts, length in zip(token_counts, lengths, strict=True):
        score = 0.0
        for token in query_tokens:
            term_freq = counts[token]
            if term_freq == 0:
                continue
            idf = math.log(1 + (total - doc_freq[token] + 0.5) / (doc_freq[token] + 0.5))
            score += idf * term_freq * (k1 + 1) / (term_freq + k1 * (1 - b + b * length / average))
        scores.append(score)
    return scores


class AgentState(TypedDict, total=False):
    question: str
    history: list[dict[str, Any]]
    recall: Recall | None
    memories: list[Memory]
    summary: Row | None
    record: Record | None
    usage: dict[str, int]
    notices: list[str]
    prompt: str
    retrieved: list[dict[str, Any]]
    answer: str
    sources: list[dict[str, Any]]


class Agent:
    def __init__(
        self,
        embedder: Embedder,
        repo: DocumentRepo,
        llm: LLM,
        *,
        memory_llm: LLM | None = None,
        context: ContextBuilder | None = None,
    ) -> None:
        self.embedder = embedder
        self.repo = repo
        self.llm = llm
        self.memory_llm = memory_llm or llm
        self.context = context or ContextBuilder()
        self.graph = self._build()

    def _retrieve_node(self, state: AgentState) -> dict[str, Any]:
        question = state["question"]
        vector = self.embedder.embed(question, is_query=True)
        docs = self._retrieve(question, vector)
        recall = state.get("recall")
        return {"retrieved": docs, "memories": recall(vector) if recall else []}

    def _context_node(self, state: AgentState) -> AgentState:
        plan = self.context.build(
            state["question"],
            docs=state["retrieved"],
            history=state.get("history", []),
            memories=state["memories"],
            summary=state.get("summary"),
        )
        if record := state.get("record"):
            record(plan)
        if plan.truncated:
            plan.notices.append("context_truncated")
        return {
            "prompt": plan.prompt,
            "sources": self._to_sources(plan.docs),
            "usage": plan.usage,
            "notices": plan.notices,
        }

    def _answer_model(self, state: AgentState) -> LLM:
        if isinstance(self.llm, LangfuseLLM):
            return self.llm.with_usage(state["usage"])
        return self.llm

    def _generate_node(self, state: AgentState) -> dict[str, Any]:
        if isinstance(self.llm, ModelGateway):
            return {"answer": self.llm.answer(state["prompt"], state["usage"], state["notices"])}
        return {"answer": self._answer_model(state).invoke(state["prompt"])}

    def stream(
        self,
        question: str,
        history: list[dict[str, Any]] | None = None,
        *,
        recall: Recall | None = None,
        summary: Row | None = None,
        record: Record | None = None,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        try:
            yield ("step", {"step": "embedding", "message": "正在编码问题"})
            yield ("step", {"step": "retrieval", "message": "正在检索相关资料"})
            state = AgentState(
                question=question,
                recall=recall,
                history=history or [],
                summary=summary,
                record=record,
            )
            state.update(self._retrieve_node(state))
            context = self._context_node(state)
            sources = context["sources"]
            if "context_truncated" in context["notices"]:
                yield ("context_truncated", {"message": "已根据上下文预算裁剪部分内容。"})
            yield ("sources", {"sources": sources})
            yield ("step", {"step": "generation", "message": "正在生成回答"})
            chunks: list[str] = []
            if isinstance(self.llm, ModelGateway):
                events = self.llm.stream_events(context["prompt"], context["usage"])
            else:
                events = (
                    ("token", t) for t in self._answer_model(context).stream(context["prompt"])
                )
            for event, token in events:
                if event != "token":
                    context["notices"].append(event)
                    yield event, {"message": token}
                    continue
                chunks.append(token)
                yield ("token", {"token": token})
            answer = "".join(chunks)
            yield ("done", {"answer": answer, "sources": sources})
        except OpenAIError:
            yield ("error", {"error": "模型服务调用失败，请稍后重试。"})
        except Exception as exc:
            yield ("error", {"error": str(exc)})

    def _retrieve(self, question: str, vector: list[float]) -> list[dict[str, Any]]:
        candidates = self.repo.search(vector, top_k=30)
        if not candidates:
            return []
        bm25 = _bm25_scores(question, candidates)
        max_bm25 = max(bm25) or 1.0
        ranked = sorted(
            zip(candidates, bm25, strict=True),
            key=lambda item: 0.3 * float(item[0]["score"]) + 0.7 * (item[1] / max_bm25),
            reverse=True,
        )
        return [doc for doc, _ in ranked[:5]]

    @staticmethod
    def _to_sources(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        sources: list[dict[str, Any]] = []
        for doc in docs:
            sources.append(
                {
                    "id": doc["id"],
                    "content": doc["content"],
                    "metadata": doc["metadata"],
                    "score": doc["score"],
                }
            )
        return sources

    def _build(self) -> Any:
        graph = StateGraph(AgentState)
        graph.add_node("retrieve", self._retrieve_node)
        graph.add_node("build_context", self._context_node)
        graph.add_node("generate", self._generate_node)
        graph.add_edge(START, "retrieve")
        graph.add_edge("retrieve", "build_context")
        graph.add_edge("build_context", "generate")
        graph.add_edge("generate", END)
        return graph.compile()

    def invoke(
        self,
        question: str,
        history: list[dict[str, Any]] | None = None,
        *,
        recall: Recall | None = None,
        summary: Row | None = None,
        record: Record | None = None,
    ) -> dict[str, Any]:
        self.context.required(question)
        return self.graph.invoke(
            {
                "question": question,
                "history": history or [],
                "recall": recall,
                "summary": summary,
                "record": record,
            }
        )

    def node_names(self) -> list[str]:
        graph = self.graph.get_graph()
        nodes = getattr(graph, "nodes", {})
        return [name for name in nodes if name not in {"__start__", "__end__"}]
