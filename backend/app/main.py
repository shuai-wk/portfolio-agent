import json
from collections.abc import Iterator
from typing import Any
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.responses import StreamingResponse

from .agent import Agent
from .config import Settings, get_settings
from .conversation_service import ConversationService
from .db import DocumentRepo, PgVectorRepo
from .dependencies import get_tenant_store, get_visitor
from .embeddings import build_embedder
from .llm import LangfuseLLM, build_langfuse, build_llm
from .schemas import (
    AskRequest,
    AskResponse,
    Conversation,
    ConversationAskResponse,
    ConversationCreateRequest,
    Message,
    Source,
)
from .tenant_store import TenantStore

app = FastAPI(title="portfolio-agent backend")


def build_agent(settings: Settings) -> Agent:
    embedder = build_embedder(settings)
    repo: DocumentRepo = PgVectorRepo(
        settings.database_url,
        tenant_id=settings.default_tenant_id,
    )
    tracer = build_langfuse(settings)
    llm = LangfuseLLM(build_llm(settings), tracer)
    extractor = LangfuseLLM(build_llm(settings, for_memory=True), tracer, for_memory=True)
    return Agent(embedder=embedder, repo=repo, llm=llm, memory_llm=extractor)


_agent: Agent | None = None


def get_agent() -> Agent:
    global _agent
    if _agent is None:
        _agent = build_agent(get_settings())
    return _agent


def get_conversation_service(
    agent: Agent = Depends(get_agent),
    store: TenantStore = Depends(get_tenant_store),
) -> ConversationService:
    return ConversationService(agent, store)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/agent")
def health_agent(agent: Agent = Depends(get_agent)) -> dict[str, list[str]]:
    return {"nodes": agent.node_names()}


@app.post("/api/ask", response_model=AskResponse)
def ask(request: AskRequest, agent: Agent = Depends(get_agent)) -> AskResponse:
    result = agent.invoke(request.question)
    return AskResponse(
        answer=result["answer"],
        sources=[Source(**source) for source in result["sources"]],
    )


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _stream_events(agent: Agent, question: str) -> Iterator[str]:
    for event, data in agent.stream(question):
        yield _sse(event, data)


@app.post("/api/ask/stream")
def ask_stream(request: AskRequest, agent: Agent = Depends(get_agent)) -> StreamingResponse:
    return StreamingResponse(
        _stream_events(agent, request.question),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.post("/api/conversations", response_model=Conversation)
def create_conversation(
    request: ConversationCreateRequest,
    visitor: dict[str, Any] = Depends(get_visitor),
    service: ConversationService = Depends(get_conversation_service),
) -> Conversation:
    conversation = service.create_conversation(
        visitor["id"],
        title=request.title,
    )
    return Conversation(**conversation)


@app.get("/api/conversations", response_model=list[Conversation])
def list_conversations(
    visitor: dict[str, Any] = Depends(get_visitor),
    service: ConversationService = Depends(get_conversation_service),
) -> list[Conversation]:
    return [
        Conversation(**conversation)
        for conversation in service.list_conversations(visitor["id"])
    ]


@app.get(
    "/api/conversations/{conversation_id}/messages",
    response_model=list[Message],
)
def list_messages(
    conversation_id: UUID,
    visitor: dict[str, Any] = Depends(get_visitor),
    service: ConversationService = Depends(get_conversation_service),
) -> list[Message]:
    try:
        messages = service.list_messages(visitor["id"], conversation_id)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return [Message(**message) for message in messages]


@app.post(
    "/api/conversations/{conversation_id}/ask",
    response_model=ConversationAskResponse,
)
def ask_in_conversation(
    conversation_id: UUID,
    request: AskRequest,
    visitor: dict[str, Any] = Depends(get_visitor),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationAskResponse:
    try:
        result = service.ask(
            visitor["id"],
            conversation_id,
            question=request.question,
            client_message_id=request.client_message_id,
        )
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return ConversationAskResponse(
        conversation_id=result["conversation_id"],
        user_message_id=result["user_message_id"],
        assistant_message_id=result["assistant_message_id"],
        answer=result["answer"],
        sources=[Source(**source) for source in result["sources"]],
    )


@app.post("/api/conversations/{conversation_id}/ask/stream")
def ask_in_conversation_stream(
    conversation_id: UUID,
    request: AskRequest,
    visitor: dict[str, Any] = Depends(get_visitor),
    service: ConversationService = Depends(get_conversation_service),
) -> StreamingResponse:
    try:
        events = service.stream(
            visitor["id"],
            conversation_id,
            question=request.question,
            client_message_id=request.client_message_id,
        )
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return StreamingResponse(
        _encode_events(events),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


def _encode_events(events: Iterator[tuple[str, dict[str, Any]]]) -> Iterator[str]:
    for event, data in events:
        yield _sse(event, data)
