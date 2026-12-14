"""Budget the complete model input before generation, including labels and separators."""

import json
from dataclasses import dataclass, field
from typing import Any

from .llm import SYSTEM_INSTRUCTION, VISITOR_CONTEXT

PROMPT_VERSION = "portfolio-v4"
COUNTER = "utf8_upper_bound"
HEADROOM = 64
WEIGHTS = {"document": 45, "history": 30, "memory": 15, "summary": 10}
HEADERS = {
    "document": "\n\nContexts:\n",
    "history": "\n\nHistory:\n",
    "memory": "\n\n" + VISITOR_CONTEXT,
    "summary": "\n\nSummary:\n",
}

type Row = dict[str, Any]
type Memory = str | Row


def count_tokens(text: str) -> int:
    """Offline conservative estimate for byte-level tokenizers, not billable usage."""
    return len(text.encode("utf-8"))


def clip(text: str, limit: int) -> str:
    if count_tokens(text) <= limit:
        return text
    if limit < 4:
        return ""
    prefix = text.encode("utf-8")[: limit - 3].decode("utf-8", errors="ignore")
    return prefix + "…" if prefix else ""


class ContextOverflow(ValueError):
    """The current question and required instructions cannot fit."""


@dataclass
class ContextPlan:
    prompt: str
    docs: list[Row]
    budget: int
    included: list[Row]
    dropped: list[Row]
    fallback: bool = False
    usage: dict[str, int] = field(default_factory=dict)
    notices: list[str] = field(default_factory=list)

    @property
    def used(self) -> int:
        return count_tokens(self.prompt)

    @property
    def truncated(self) -> bool:
        return any(
            row["reason"] in ("budget", "clipped", "pending_summary") for row in self.dropped
        )

    def stats(self) -> Row:
        return {
            "token_budget": self.budget,
            "tokens_used": self.used,
            "counter": COUNTER,
            "provider_usage": self.usage,
            "notices": self.notices,
            "truncated": self.truncated,
        }


@dataclass
class Item:
    source: Row
    prefix: str
    content: str
    reference: Row

    @property
    def cost(self) -> int:
        return count_tokens(self.prefix + self.content + "\n")


def _allocate(groups: dict[str, list[Item]], remaining: int) -> dict[str, int]:
    """Redistribute unused shares from short or absent sections to busy ones."""
    demand = {
        kind: count_tokens(HEADERS[kind]) + sum(i.cost for i in items)
        for kind, items in groups.items()
        if items
    }
    shares = dict.fromkeys(groups, 0)
    while demand and remaining > 0:
        total = sum(WEIGHTS[k] for k in demand)
        for kind in list(demand):
            grant = min(demand[kind], remaining * WEIGHTS[kind] // total)
            shares[kind] += grant
            remaining -= grant
            total -= WEIGHTS[kind]
            demand[kind] -= grant
            if not demand[kind]:
                del demand[kind]
    return shares


class ContextBuilder:
    def __init__(self, window: int = 32768, reserve: int = 1024) -> None:
        self.budget = window - reserve - HEADROOM
        if reserve < 1 or self.budget <= count_tokens(SYSTEM_INSTRUCTION) + 32:
            raise ValueError("context window too small for instructions and output reserve")

    def required(self, question: str) -> str:
        prompt = SYSTEM_INSTRUCTION + "\n\nQuestion: " + question
        if count_tokens(prompt) > self.budget:
            raise ContextOverflow("当前问题超过上下文预算，请缩短问题。")
        return prompt

    def build(
        self,
        question: str,
        *,
        docs: list[Row],
        history: list[Row],
        memories: list[Memory],
        summary: Row | None = None,
    ) -> ContextPlan:
        base = self.required(question)
        system_cost = count_tokens(SYSTEM_INSTRUCTION)
        plan = ContextPlan(
            base,
            [],
            self.budget,
            [
                {"kind": "system", "tokens": system_cost, "counter": COUNTER},
                {"kind": "question", "tokens": count_tokens(base) - system_cost},
            ],
            [],
        )
        groups: dict[str, list[Item]] = {kind: [] for kind in WEIGHTS}
        inputs = {
            "document": docs,
            "history": list(reversed(history)),
            "memory": [{"content": m} if isinstance(m, str) else m for m in memories],
            "summary": [summary] if summary else [],
        }
        for kind, rows in inputs.items():
            seen: set[str] = set()
            for index, row in enumerate(rows):
                ref = {"kind": kind, "id": str(row.get("id", index))}
                if kind == "summary":
                    ref.update(
                        {
                            k: str(row[k])
                            for k in ("version", "from_message_id", "to_message_id")
                            if k in row
                        }
                    )
                content = row["content"].strip()
                role = row.get("role", "")
                key = role + ":" + " ".join(content.casefold().split())
                if not content or (kind != "history" and key in seen):
                    reason = "duplicate" if content else "empty"
                    plan.dropped.append({**ref, "reason": reason})
                    continue
                seen.add(key)
                prefix = ""
                if kind == "document":
                    prefix = f"[{len(groups[kind]) + 1}] "
                elif kind == "history":
                    prefix = f"{role.title()}: "
                elif kind == "memory":
                    content = json.dumps(content, ensure_ascii=False)
                groups[kind].append(Item(row, prefix, content, ref))

        shares = _allocate(groups, self.budget - plan.used)
        for kind, items in groups.items():
            header = HEADERS[kind]
            left = shares[kind] - count_tokens(header)
            lines: list[str] = []
            for item in items:
                content = item.content
                if item.cost > left:
                    # Never turn a preference or constraint into a partial instruction.
                    limit = left - count_tokens(item.prefix + "\n")
                    content = "" if kind == "memory" or limit < 16 else clip(content, limit)
                    plan.dropped.append(
                        {
                            **item.reference,
                            "reason": "clipped" if content else "budget",
                            "omitted_tokens": count_tokens(item.content) - count_tokens(content),
                        }
                    )
                    if not content:
                        continue
                line = item.prefix + content + "\n"
                lines.append(line)
                left -= count_tokens(line)
                plan.included.append(
                    {
                        **item.reference,
                        "tokens": count_tokens(line)
                        + (count_tokens(header) if len(lines) == 1 else 0),
                    }
                )
                if kind == "document":
                    plan.docs.append({**item.source, "content": content})
            if lines:
                if kind == "history":
                    lines.reverse()
                plan.prompt += header + "".join(lines)
        return plan
