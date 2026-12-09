import hashlib
import secrets


def create_visitor_token() -> str:
    return secrets.token_urlsafe(32)


def hash_visitor_token(token: str) -> str:
    if not token:
        raise ValueError("visitor token must not be empty")
    return hashlib.sha256(token.encode("utf-8")).hexdigest()
