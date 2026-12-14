"""Deterministic synthetic project notes. Run inside the benchmark service."""

import random
from collections.abc import Iterator

import httpx
import psycopg
from psycopg.types.json import Jsonb

from app.config import get_settings

PREFIXES = "云星青墨流风林月海清"
SUFFIXES = "舟桥石杉野川溪帆松岛"
DOMAINS = "电商 医疗 物流 电力 教育 航运 农业 金融 工业 零售".split()
TOPICS = [
    ("缓存", "热点数据怎么加速读取", "Redis Memcached Caffeine"),
    ("检索", "怎么查找相似文档", "pgvector Milvus Faiss"),
    ("调度", "怎么安排定时任务", "Airflow Dagster Quartz"),
    ("监控", "如何采集运行指标", "Prometheus Zabbix Datadog"),
    ("队列", "怎么传递异步消息", "Kafka RabbitMQ Pulsar"),
    ("日志", "如何集中收集日志", "Loki Fluentd Logstash"),
    ("存储", "业务记录存在哪个数据库", "PostgreSQL MySQL MongoDB"),
    ("网关", "用什么管理接口流量", "Kong APISIX Envoy"),
    ("发布", "用什么自动部署服务", "ArgoCD Jenkins GitLab"),
    ("追踪", "用什么串联跨服务调用", "Jaeger Zipkin SkyWalking"),
]


def records() -> Iterator[tuple[str, str, str, str]]:
    rng = random.Random(710)
    for a in PREFIXES:
        for b in SUFFIXES:
            for domain in DOMAINS:
                project = a + b + domain
                for topic, intent, choices in TOPICS:
                    tech = rng.choice(choices.split())
                    key = project + topic
                    text = f"{project}项目的{topic}模块选用 {tech}，由平台组负责维护。"
                    yield key, text, f"{project}项目{intent}？", f"{project}的{topic}模块用了什么？"


def prepare() -> None:
    settings = get_settings()
    if "@eval-db:5432/benchmark" not in settings.database_url:
        raise RuntimeError("Dedicated benchmark database required")
    rows = list(records())
    assert len({row[0] for row in rows}) == 10000
    with psycopg.connect(settings.database_url) as db, httpx.Client(timeout=90) as client:
        if db.execute("SELECT count(*) FROM documents").fetchone()[0]:
            raise RuntimeError("Start with an empty benchmark database")
        with db.cursor().copy(
            "COPY documents (tenant_id,content,metadata,embedding) FROM STDIN"
        ) as stream:
            for i in range(0, len(rows), 32):
                batch = rows[i : i + 32]
                vectors = (
                    client.post(
                        settings.embedding_base_url.rstrip("/") + "/embed",
                        json={"inputs": [r[1] for r in batch], "truncate": True},
                    )
                    .raise_for_status()
                    .json()
                )
                for (key, content, _, _), vector in zip(batch, vectors, strict=True):
                    if len(vector) != settings.embedding_dim:
                        raise ValueError("embedding dimension mismatch")
                    stream.write_row(
                        (settings.default_tenant_id, content, Jsonb({"key": key}), str(vector))
                    )
                if i % 1024 == 0:
                    print("Embedded", i + len(batch), flush=True)
        db.execute("ANALYZE documents")
    print("Indexed", len(rows))


if __name__ == "__main__":
    prepare()
