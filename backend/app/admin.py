import hmac
import secrets
from functools import lru_cache
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, SecretStr, ValidationError
from redis import Redis

from .config import Settings, get_settings
from .dependencies import get_tenant_store
from .embeddings import Embedder, build_embedder
from .memory import FIELDS, SENSITIVE, MemoryFact
from .tenant_store import TenantStore

COOKIE = "portfolio_admin"
TTL = 8 * 3600
router = APIRouter(prefix="/api/admin")


class Login(BaseModel):
    password: SecretStr


class Edit(BaseModel):
    value: str


@lru_cache(maxsize=1)
def _redis(url: str) -> Redis:
    return Redis.from_url(url, socket_timeout=2, socket_connect_timeout=2)


def admin_cache(settings: Settings = Depends(get_settings)) -> Redis:
    if not settings.redis_url:
        raise HTTPException(503, "admin disabled")
    return _redis(settings.redis_url)


def admin_embedder(settings: Settings = Depends(get_settings)) -> Embedder:
    return build_embedder(settings)


def session_key(settings: Settings, token: str) -> str:
    digest = hmac.digest(settings.admin_password.encode(), token.encode(), "sha256").hex()
    return f"admin:{settings.default_tenant_id}:session:{digest}"


def check_enabled(settings: Settings) -> None:
    if not settings.admin_password.strip():
        raise HTTPException(503, "admin disabled")


def require_admin(
    request: Request,
    settings: Settings = Depends(get_settings),
    cache: Redis = Depends(admin_cache),
) -> str:
    check_enabled(settings)
    token = request.cookies.get(COOKIE)
    if not token:
        raise HTTPException(401, "login required")
    key = session_key(settings, token)
    if not cache.exists(key):
        raise HTTPException(401, "login required")
    return key


@router.post("/session", status_code=204)
def login(
    body: Login,
    response: Response,
    settings: Settings = Depends(get_settings),
    cache: Redis = Depends(admin_cache),
) -> None:
    check_enabled(settings)
    attempts = f"admin:{settings.default_tenant_id}:attempts"
    count = cache.incr(attempts)
    if count == 1:
        cache.expire(attempts, 60)
    if count > 10:
        raise HTTPException(429, "try again later")
    if not secrets.compare_digest(
        settings.admin_password.encode(), body.password.get_secret_value().encode()
    ):
        raise HTTPException(401, "invalid credentials")
    cache.delete(attempts)
    token = secrets.token_urlsafe(32)
    cache.set(session_key(settings, token), "1", ex=TTL)
    response.set_cookie(
        COOKIE,
        token,
        max_age=TTL,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="strict",
        path="/api/admin",
    )


@router.delete("/session", status_code=204)
def logout(
    response: Response, key: str = Depends(require_admin), cache: Redis = Depends(admin_cache)
) -> None:
    cache.delete(key)
    response.delete_cookie(COOKIE, path="/api/admin")


protected = APIRouter(prefix="/visitors", dependencies=[Depends(require_admin)])


@protected.get("")
def visitors(store: TenantStore = Depends(get_tenant_store)) -> list[dict[str, Any]]:
    return store.admin_visitors()


@protected.get("/{visitor_id}")
def overview(visitor_id: UUID, store: TenantStore = Depends(get_tenant_store)) -> dict[str, Any]:
    result = store.admin_overview(visitor_id)
    if result is None:
        raise HTTPException(404, "visitor unavailable")
    return {**result, "memories": store.list_memories_for_admin(visitor_id)}


@protected.get("/{visitor_id}/traces/{conversation_id}/{request_id}")
def trace(
    visitor_id: UUID,
    conversation_id: UUID,
    request_id: UUID,
    store: TenantStore = Depends(get_tenant_store),
) -> dict[str, Any]:
    result = store.get_context_trace(conversation_id, visitor_id, str(request_id))
    if result is None:
        raise HTTPException(404, "trace unavailable")
    return result


def changed(count: int | None) -> dict[str, int]:
    if not count:
        raise HTTPException(404, "memory unavailable")
    return {"changed": count}


@protected.patch("/{visitor_id}/memories/{memory_id}")
def edit(
    visitor_id: UUID,
    memory_id: UUID,
    body: Edit,
    store: TenantStore = Depends(get_tenant_store),
    embedder: Embedder = Depends(admin_embedder),
) -> dict[str, int]:
    rows = store.list_memories_for_admin(visitor_id)
    key = next((m["dedupe_key"] for m in rows if m["id"] == memory_id), None)
    if key not in FIELDS:
        raise HTTPException(404, "memory unavailable")
    if SENSITIVE.search(body.value):
        raise HTTPException(422, "sensitive value")
    try:
        fact = MemoryFact(key=key, value=body.value, confidence=1.0, importance=1.0)
    except ValidationError as exc:
        raise HTTPException(422, "invalid value") from exc
    return changed(store.admin_change(visitor_id, memory_id, fact, embedder.embed(fact.content)))


@protected.delete("/{visitor_id}/memories/{memory_id}")
def remove(
    visitor_id: UUID, memory_id: UUID, store: TenantStore = Depends(get_tenant_store)
) -> dict[str, int]:
    return changed(store.admin_change(visitor_id, memory_id))


@protected.delete("/{visitor_id}/memories")
def reset(visitor_id: UUID, store: TenantStore = Depends(get_tenant_store)) -> dict[str, int]:
    count = store.admin_change(visitor_id)
    if count is None:
        raise HTTPException(404, "visitor unavailable")
    return {"changed": count}


router.include_router(protected)
