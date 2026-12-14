"""Run from the isolated Compose service. --live consumes Flash credits."""

import argparse
import json
import math
import random
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import httpx
import psycopg
from scale_corpus import records

from app.agent import Agent
from app.config import get_settings
from app.main import build_agent
from app.memory import EXTRACTION_PROMPT, extract_facts

type Row = dict[str, Any]
ROOT = Path(__file__).parent


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    return round(sorted(values)[math.ceil(p * len(values)) - 1], 2)


def run_load(fn: Callable[[str], Row], queries: list[str], concurrency: int) -> Row:
    def timed(q: str) -> Row:
        start = perf_counter()
        try:
            result = fn(q)
        except Exception as exc:
            result = {"error": type(exc).__name__}
        return {**result, "ms": round((perf_counter() - start) * 1000, 2)}

    start = perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = list(pool.map(timed, queries))
    elapsed = perf_counter() - start
    good = [r for r in rows if "error" not in r]
    out = {
        "clients": concurrency,
        "requests": len(rows),
        "success": len(good),
        "errors": dict(Counter(r["error"] for r in rows if "error" in r)),
        "success_rps": round(len(good) / elapsed, 2),
    }
    for name in ["ms", "ttft_ms"]:
        values = [r[name] for r in good if name in r]
        if values:
            out[name] = {f"p{p}": percentile(values, p / 100) for p in (50, 95, 99)}
    print(out, flush=True)
    return {**out, "samples": rows}


def quality(agent: Agent, samples: list[tuple[str, str]]) -> Row:
    details = []
    for key, question in samples:
        vector = agent.embedder.embed(question, is_query=True)
        vector_only = agent.repo.search(vector, top_k=30)
        hybrid = agent._retrieve(question, vector)
        item: Row = {"key": key, "query": question}
        for method, docs in (("dense", vector_only[:5]), ("hybrid", hybrid)):
            item[method] = next(
                (i for i, d in enumerate(docs, 1) if d["metadata"]["key"] == key), 0
            )
        details.append(item)
    summary = {}
    for method in ["dense", "hybrid"]:
        ranks = [item[method] for item in details]
        summary[method] = {
            "recall1": ranks.count(1) / len(ranks),
            "recall5": sum(bool(rank) for rank in ranks) / len(ranks),
            "mrr5": round(sum(1 / rank for rank in ranks if rank) / len(ranks), 4),
        }
    print(summary, flush=True)
    return {**summary, "samples": details}


def stream(client: httpx.Client, question: str) -> Row:
    start = perf_counter()
    first = None
    pieces = []
    with client.stream("POST", "/api/ask/stream", json={"question": question}) as res:
        res.raise_for_status()
        event = ""
        for line in res.iter_lines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:])
                if event == "token" and data["token"]:
                    if first is None:
                        first = (perf_counter() - start) * 1000
                    pieces.append(data["token"])
                if event == "done" and first is not None and data["answer"] == "".join(pieces):
                    return {"ttft_ms": round(first, 2), "chars": len(data["answer"])}
                if event in ("error", "fallback_used"):
                    break
    raise RuntimeError("Incomplete Flash response")


def memory(agent: Agent) -> Row:
    cases = [
        ("我的职业是后端工程师。", {"role": "后端工程师"}),
        ("我一直喜欢简洁的回答。", {"style": "简洁"}),
        ("今后请一直用中文回答。", {"language": "中文"}),
        ("我长期关注向量检索。", {"focus": "向量检索"}),
        ("我在物流行业工作。", {"domain": "物流"}),
        ("我原来偏好详细，现在改成简洁。", {"style": "简洁"}),
        ("作者是产品经理吗？", {}),
        ("假如我是架构师，会关注什么？", {}),
        ("只在这一轮用英文回答。", {}),
        ("这段引文是“我是一名教师”。", {}),
    ]
    rows = []
    for question, expected in cases:
        try:
            raw = agent.memory_llm.invoke(
                EXTRACTION_PROMPT + json.dumps(question, ensure_ascii=False)
            )
            facts = extract_facts(question, raw, strict=True)
            actual = {fact.key: fact.value for fact in facts}
        except Exception as exc:
            actual = {"error": type(exc).__name__}
        rows.append(
            {"input": question, "expected": expected, "actual": actual, "exact": expected == actual}
        )
    return {"exact_count": sum(r["exact"] for r in rows), "cases": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    settings = get_settings()
    if (
        "@eval-db:5432/benchmark" not in settings.database_url
        or settings.llm_model != "deepseek-flash"
        or settings.llm_fallback_model not in ("off", "")
        or settings.redis_url
    ):
        raise RuntimeError("Use isolated benchmark settings")
    agent = build_agent(settings)
    with psycopg.connect(settings.database_url) as db:
        n = db.execute(
            "SELECT count(*) FROM documents WHERE tenant_id=%s", (settings.default_tenant_id,)
        ).fetchone()[0]
        if n != 10000:
            raise RuntimeError("Prepare corpus first")
        version = db.execute(
            "SELECT extversion FROM pg_extension WHERE extname='vector'"
        ).fetchone()[0]
    data = random.Random(701).sample(list(records()), 176)
    report: Row = {
        "started_utc": datetime.now(UTC).isoformat(),
        "documents": n,
        "embedding": settings.embedding_model,
        "pgvector": version,
    }

    def retrieve(q: str) -> Row:
        hits = agent._retrieve_node({"question": q})["retrieved"]
        if len(hits) != 5:
            raise RuntimeError("Incomplete retrieval")
        return {"hits": len(hits)}

    if args.live:
        report["model"] = settings.llm_model
        with httpx.Client(base_url="http://127.0.0.1:8000", timeout=90) as client:
            report["stream"] = [
                run_load(lambda q: stream(client, q), [r[3] + "只答技术名。" for r in batch], c)
                for c, batch in [(1, data[164:168]), (4, data[168:176])]
            ]
        report["memory"] = memory(agent)
    else:
        for col, label in [(3, "direct"), (2, "paraphrase")]:
            report[label] = quality(agent, [(r[0], r[col]) for r in data[:100]])
        report["retrieval"] = [
            run_load(retrieve, [r[2] for r in data[100:164]], c) for c in (1, 4, 8)
        ]
    path = ROOT / ("stage7_flash.json" if args.live else "stage7_retrieval.json")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if any(r["errors"] for r in report["stream" if args.live else "retrieval"]) or (
        args.live and any("error" in case["actual"] for case in report["memory"]["cases"])
    ):
        raise RuntimeError(f"Request failures recorded in {path.name}")


if __name__ == "__main__":
    main()
