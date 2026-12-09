import json
import math
import zlib
from typing import Protocol
from urllib.request import Request, urlopen

from openai import OpenAI

from .config import Settings


class Embedder(Protocol):
    def embed(self, text: str, *, is_query: bool = False) -> list[float]: ...


class MockEmbedder:
    def __init__(self, dim: int) -> None:
        self.dim = dim

    def embed(self, text: str, *, is_query: bool = False) -> list[float]:
        vector = [0.0] * self.dim
        for index, char in enumerate(text):
            vector[index % self.dim] += ord(char) / 255.0
        norm = max(1.0, sum(value * value for value in vector) ** 0.5)
        return [round(value / norm, 6) for value in vector]


class LexicalEmbedder:
    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, text: str, *, is_query: bool = False) -> list[float]:
        vector = [0.0] * self.dim
        normalized = text.lower()
        for index in range(len(normalized) - 1):
            gram = normalized[index : index + 2]
            vector[zlib.crc32(gram.encode("utf-8")) % self.dim] += 1.0
        for index in range(len(normalized) - 2):
            gram = normalized[index : index + 3]
            vector[zlib.crc32(gram.encode("utf-8")) % self.dim] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


class OpenAICompatibleEmbedder:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        query_prefix: str = "",
    ) -> None:
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.query_prefix = query_prefix

    def embed(self, text: str, *, is_query: bool = False) -> list[float]:
        value = f"{self.query_prefix}{text}" if is_query else text
        response = self.client.embeddings.create(model=self.model, input=value)
        return [float(value) for value in response.data[0].embedding]


class BgeTeiEmbedder:
    def __init__(
        self,
        base_url: str,
        query_prefix: str,
        *,
        api_key: str = "",
        timeout_seconds: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.query_prefix = query_prefix
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    def embed(self, text: str, *, is_query: bool = False) -> list[float]:
        value = f"{self.query_prefix}{text}" if is_query else text
        body = json.dumps({"inputs": value, "truncate": True}).encode("utf-8")
        request = Request(
            f"{self.base_url}/embed",
            data=body,
            headers={
                "Content-Type": "application/json",
                **(
                    {"Authorization": f"Bearer {self.api_key}"}
                    if self.api_key
                    else {}
                ),
            },
            method="POST",
        )
        with urlopen(request, timeout=self.timeout_seconds) as response:
            payload = json.loads(response.read().decode("utf-8"))
        vector = payload[0] if payload and isinstance(payload[0], list) else payload
        values = [float(value) for value in vector]
        norm = math.sqrt(sum(value * value for value in values)) or 1.0
        return [value / norm for value in values]


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "bge":
        return BgeTeiEmbedder(
            settings.embedding_base_url,
            settings.embedding_query_prefix,
            api_key=settings.embedding_api_key,
            timeout_seconds=settings.embedding_timeout_seconds,
        )
    if settings.embedding_provider == "openai":
        if not settings.embedding_model:
            raise ValueError("EMBEDDING_MODEL is required for the openai provider")
        return OpenAICompatibleEmbedder(
            settings.embedding_base_url,
            settings.embedding_api_key,
            settings.embedding_model,
            settings.embedding_query_prefix,
        )
    if settings.embedding_provider == "lexical":
        return LexicalEmbedder(settings.embedding_dim)
    raise ValueError(f"unsupported embedding provider: {settings.embedding_provider}")

