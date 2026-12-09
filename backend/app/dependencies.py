from typing import Any

from fastapi import Depends, HTTPException, Request, Response, status

from .config import Settings, get_settings
from .identity import create_visitor_token, hash_visitor_token
from .tenant_store import TenantStore


def get_tenant_store(
    settings: Settings = Depends(get_settings),
) -> TenantStore:
    return TenantStore(
        settings.database_url,
        settings.default_tenant_id,
        visitor_retention_days=settings.visitor_retention_days,
        conversation_retention_days=settings.conversation_retention_days,
        memory_retention_days=settings.memory_retention_days,
    )


def get_visitor(
    request: Request,
    response: Response,
    settings: Settings = Depends(get_settings),
    store: TenantStore = Depends(get_tenant_store),
) -> dict[str, Any]:
    header_token = request.headers.get("X-Visitor-Token", "").strip()
    cookie_token = request.cookies.get(settings.visitor_cookie_name, "").strip()
    token = header_token or cookie_token

    visitor = store.resolve_visitor_token(hash_visitor_token(token)) if token else None
    if visitor is None and header_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid visitor token",
        )
    if visitor is None:
        token = create_visitor_token()
        visitor = store.create_visitor({"source": "anonymous"})
        store.register_visitor_token(visitor["id"], hash_visitor_token(token))

    response.set_cookie(
        key=settings.visitor_cookie_name,
        value=token,
        max_age=settings.visitor_retention_days * 24 * 60 * 60,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="lax",
    )
    return visitor
