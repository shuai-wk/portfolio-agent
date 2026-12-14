from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    client_message_id: str | None = Field(default=None, min_length=1, max_length=128)


class ConversationCreateRequest(BaseModel):
    title: str = Field(default="新会话", min_length=1, max_length=120)


class Conversation(BaseModel):
    id: UUID
    tenant_id: UUID
    visitor_id: UUID
    title: str
    status: str
    metadata: dict[str, Any]
    created_at: datetime
    updated_at: datetime
    last_message_at: datetime | None
    expires_at: datetime


class Message(BaseModel):
    id: UUID
    tenant_id: UUID
    conversation_id: UUID
    role: str
    content: str
    token_count: int
    client_message_id: str | None
    metadata: dict[str, Any]
    created_at: datetime


class Source(BaseModel):
    id: int
    content: str
    metadata: dict
    score: float


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


class ContextUsage(BaseModel):
    request_id: str | None = None
    counter: str
    provider_usage: dict[str, int]
    notices: list[str] = Field(default_factory=list)
    token_budget: int
    tokens_used: int
    truncated: bool


class ConversationAskResponse(AskResponse):
    context: ContextUsage | None
    conversation_id: UUID
    user_message_id: UUID
    assistant_message_id: UUID

