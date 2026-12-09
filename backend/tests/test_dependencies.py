from uuid import uuid4

import pytest
from fastapi import HTTPException, Request, Response

from app.config import Settings
from app.dependencies import get_visitor
from app.identity import hash_visitor_token


class FakeStore:
    def __init__(self) -> None:
        self.visitors = {}
        self.tokens = {}

    def create_visitor(self, metadata: dict) -> dict:
        visitor = {"id": uuid4(), "metadata": metadata}
        self.visitors[visitor["id"]] = visitor
        return visitor

    def register_visitor_token(self, visitor_id, token_hash: str) -> dict:
        self.tokens[token_hash] = visitor_id
        return {"visitor_id": visitor_id}

    def resolve_visitor_token(self, token_hash: str) -> dict | None:
        visitor_id = self.tokens.get(token_hash)
        return self.visitors.get(visitor_id) if visitor_id else None


def make_request(token: str = "") -> Request:
    headers = [(b"x-visitor-token", token.encode())] if token else []
    return Request({"type": "http", "method": "GET", "path": "/", "headers": headers})


def test_new_visitor_receives_http_only_cookie() -> None:
    store = FakeStore()
    response = Response()

    visitor = get_visitor(
        make_request(),
        response,
        settings=Settings(cookie_secure=False),
        store=store,
    )

    assert visitor["id"] in store.visitors
    assert "portfolio_visitor=" in response.headers["set-cookie"]
    assert "HttpOnly" in response.headers["set-cookie"]


def test_existing_cross_browser_token_is_reused() -> None:
    store = FakeStore()
    visitor = store.create_visitor({})
    token = "cross-browser-token"
    store.register_visitor_token(visitor["id"], hash_visitor_token(token))
    response = Response()

    resolved = get_visitor(
        make_request(token),
        response,
        settings=Settings(cookie_secure=False),
        store=store,
    )

    assert resolved["id"] == visitor["id"]


def test_invalid_cross_browser_token_is_rejected() -> None:
    with pytest.raises(HTTPException) as exc:
        get_visitor(
            make_request("invalid-token"),
            Response(),
            settings=Settings(cookie_secure=False),
            store=FakeStore(),
        )

    assert exc.value.status_code == 401
