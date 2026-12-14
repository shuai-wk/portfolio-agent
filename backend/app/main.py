import json
from collections.abc import Iterator
from typing import Any
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse, StreamingResponse

from .admin import router as admin_router
from .agent import Agent
from .cache import with_cache
from .config import Settings, get_settings
from .context import ContextBuilder, ContextOverflow
from .conversation_service import ConversationService
from .db import DocumentRepo, PgVectorRepo
from .dependencies import get_tenant_store, get_visitor
from .embeddings import build_embedder
from .gateway import ModelGateway, ModelUnavailable
from .llm import LangfuseLLM, LLMConfigurationError, build_langfuse, build_llm
from .schemas import (
    AskRequest,
    AskResponse,
    Conversation,
    ConversationAskResponse,
    ConversationCreateRequest,
    Message,
    Source,
)
from .tenant_store import RequestConflict, TenantStore

app = FastAPI(title="portfolio-agent backend")
app.include_router(admin_router)


@app.exception_handler(RequestConflict)
async def request_conflict(request: Request, exc: RequestConflict) -> JSONResponse:
    return JSONResponse(status_code=409, content={"detail": str(exc)})


@app.exception_handler(ModelUnavailable)
async def model_unavailable(request: Request, exc: ModelUnavailable) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(ContextOverflow)
async def context_too_large(request: Request, exc: ContextOverflow) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": str(exc)})


def build_agent(settings: Settings) -> Agent:
    embedder = with_cache(build_embedder(settings), settings)
    repo: DocumentRepo = PgVectorRepo(
        settings.database_url,
        tenant_id=settings.default_tenant_id,
    )
    tracer = build_langfuse(settings)
    backup = settings.llm_fallback_model.strip()

    def gateway(*, for_memory: bool) -> ModelGateway:
        def wrapped(config: Settings) -> LangfuseLLM:
            return LangfuseLLM(
                build_llm(config, for_memory=for_memory), tracer, for_memory=for_memory
            )

        primary = wrapped(settings)
        secondary = None
        if backup and backup not in ("off", settings.llm_model):
            secondary = wrapped(settings.model_copy(update={"llm_model": backup}))
        return ModelGateway(primary, secondary, retries=settings.llm_retries)

    return Agent(
        embedder=embedder,
        repo=repo,
        llm=gateway(for_memory=False),
        memory_llm=gateway(for_memory=True),
        context=ContextBuilder(settings.llm_context_window, settings.llm_max_tokens),
    )


_agent: Agent | None = None


def get_agent() -> Agent:
    global _agent
    if _agent is None:
        try:
            _agent = build_agent(get_settings())
        except LLMConfigurationError as exc:
            raise HTTPException(status_code=503, detail="聊天模型尚未配置") from exc
    return _agent


def get_conversation_service(
    agent: Agent = Depends(get_agent),
    store: TenantStore = Depends(get_tenant_store),
    settings: Settings = Depends(get_settings),
) -> ConversationService:
    return ConversationService(agent, store, background=settings.background_jobs)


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
    agent.context.required(request.question)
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
        Conversation(**conversation) for conversation in service.list_conversations(visitor["id"])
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
        context=result["context"],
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
