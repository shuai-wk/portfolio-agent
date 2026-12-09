import json
import math
import os
from urllib.request import Request, urlopen

DIM = int(os.environ.get("EMBEDDING_DIM", "512"))
BASE_URL = os.environ.get("EMBEDDING_BASE_URL", "http://localhost:8080").rstrip("/")
QUERY_PREFIX = os.environ.get(
    "EMBEDDING_QUERY_PREFIX",
    "为这个句子生成表示以用于检索相关文章：",
)


def embed(text: str, *, is_query: bool = False) -> list[float]:
    value = f"{QUERY_PREFIX}{text}" if is_query else text
    request = Request(
        f"{BASE_URL}/embed",
        data=json.dumps({"inputs": value, "truncate": True}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode())
    vector = payload[0] if payload and isinstance(payload[0], list) else payload
    values = [float(item) for item in vector]
    norm = math.sqrt(sum(item * item for item in values)) or 1.0
    return [item / norm for item in values]
