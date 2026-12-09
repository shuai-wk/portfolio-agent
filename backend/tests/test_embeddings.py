import json

from app import embeddings
from app.config import Settings
from app.embeddings import BgeTeiEmbedder, LexicalEmbedder, build_embedder


class FakeResponse:
    def __init__(self, payload: list[list[float]]) -> None:
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        return None

    def read(self) -> bytes:
        return json.dumps(self.payload).encode()


def test_bge_query_uses_prefix_and_normalizes(monkeypatch) -> None:
    captured = {}

    def fake_urlopen(request, timeout: float):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data)
        captured["timeout"] = timeout
        return FakeResponse([[3.0, 4.0]])

    monkeypatch.setattr(embeddings, "urlopen", fake_urlopen)
    embedder = BgeTeiEmbedder(
        "http://embedding:80",
        "检索指令：",
        timeout_seconds=12,
    )

    vector = embedder.embed("技术栈", is_query=True)

    assert vector == [0.6, 0.8]
    assert captured["url"] == "http://embedding:80/embed"
    assert captured["body"]["inputs"] == "检索指令：技术栈"
    assert captured["timeout"] == 12


def test_document_embedding_does_not_use_query_prefix(monkeypatch) -> None:
    captured = {}

    def fake_urlopen(request, timeout: float):
        captured["body"] = json.loads(request.data)
        return FakeResponse([[1.0, 0.0]])

    monkeypatch.setattr(embeddings, "urlopen", fake_urlopen)
    BgeTeiEmbedder("http://embedding:80", "query:").embed("document")

    assert captured["body"]["inputs"] == "document"


def test_embedding_provider_configuration() -> None:
    bge = build_embedder(
        Settings(
            embedding_provider="bge",
            embedding_base_url="http://embedding:80",
        )
    )
    lexical = build_embedder(
        Settings(embedding_provider="lexical", embedding_dim=1024)
    )

    assert isinstance(bge, BgeTeiEmbedder)
    assert isinstance(lexical, LexicalEmbedder)
    assert lexical.dim == 1024
