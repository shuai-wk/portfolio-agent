import pytest

from app.identity import create_visitor_token, hash_visitor_token


def test_visitor_token_is_hashed_before_storage() -> None:
    token = create_visitor_token()

    assert len(token) >= 32
    assert hash_visitor_token(token) == hash_visitor_token(token)
    assert hash_visitor_token(token) != token
    assert len(hash_visitor_token(token)) == 64


def test_empty_visitor_token_is_rejected() -> None:
    with pytest.raises(ValueError, match="visitor token"):
        hash_visitor_token("")
