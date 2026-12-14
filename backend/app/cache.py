"""Cache query vectors only. Responses and visitor profiles always come from their owners."""

import hashlib
import json
import math
from contextlib import suppress

from redis import Redis
from redis.backoff import NoBackoff
from redis.exceptions import RedisError
from redis.retry import Retry

from .config import Settings
from .embeddings import Embedder


class CachedEmbedder:
    def __init__(self, inner: Embedder, settings: Settings, redis: Redis) -> None:
        self.inner = inner
        self.redis = redis
        self.ttl = settings.embedding_cache_seconds
        self.dim = settings.embedding_dim
        self.lease = max(1, int(settings.embedding_timeout_seconds) + 2)
        model = (
            settings.embedding_provider,
            settings.embedding_base_url,
            settings.embedding_model,
            self.dim,
            settings.embedding_query_prefix,
        )
        digest = hashlib.sha256(json.dumps(model).encode()).hexdigest()
        self.prefix = f"portfolio:query:{settings.default_tenant_id}:{digest}:"

    def key(self, text: str) -> str:
        return self.prefix + hashlib.sha256(text.encode()).hexdigest()

    def _get(self, key: str) -> list[float] | None:
        raw = self.redis.get(key)
        if not raw:
            return None
        try:
            data = json.loads(raw)
            if (
                isinstance(data, list)
                and len(data) == self.dim
                and all(isinstance(v, (float, int)) and math.isfinite(v) for v in data)
            ):
                return data
        except (ValueError, TypeError, OverflowError):
            return None
        return None

    def embed(self, text: str, *, is_query: bool = False) -> list[float]:
        if not is_query:
            return self.inner.embed(text)
        key = self.key(text)
        try:
            cached = self._get(key)
            if cached is not None:
                return cached
            lock = self.redis.lock(key + ":fill", timeout=self.lease, blocking_timeout=0.5)
            owned = lock.acquire()
        except RedisError:
            return self.inner.embed(text, is_query=True)
        try:
            with suppress(RedisError):
                cached = self._get(key)
                if cached is not None:
                    return cached
            vector = self.inner.embed(text, is_query=True)
            if owned:
                with suppress(RedisError):
                    self.redis.set(key, json.dumps(vector), ex=self.ttl)
            return vector
        finally:
            if owned:
                with suppress(RedisError):
                    lock.release()


def with_cache(inner: Embedder, settings: Settings) -> Embedder:
    if not settings.redis_url or not settings.embedding_cache_seconds:
        return inner
    client = Redis.from_url(
        settings.redis_url,
        socket_connect_timeout=0.3,
        socket_timeout=0.3,
        retry=Retry(NoBackoff(), 0),
    )
    return CachedEmbedder(inner, settings, client)
