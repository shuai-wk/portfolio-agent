"""Retry only before a response becomes visible to the visitor."""

import time
from collections.abc import Callable, Iterator

from openai import APIConnectionError, APIStatusError

from .llm import LLM, LangfuseLLM


class ModelUnavailable(RuntimeError):
    def __init__(self) -> None:
        super().__init__("模型服务暂时不可用，请稍后重试。")


class EmptyAnswer(RuntimeError):
    pass


def retryable(exc: Exception) -> bool:
    if isinstance(exc, (APIConnectionError, TimeoutError, ConnectionError, EmptyAnswer)):
        return True
    return isinstance(exc, APIStatusError) and (
        exc.status_code in (408, 409, 429) or exc.status_code >= 500
    )


class ModelGateway:
    def __init__(
        self,
        primary: LLM,
        fallback: LLM | None = None,
        *,
        retries: int = 1,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.retries = retries
        self.sleep = sleep

    def _events(
        self, prompt: str, usage: dict[str, int], *, stream: bool
    ) -> Iterator[tuple[str, str]]:
        for attempt in range(self.retries + 2):
            backup = attempt > self.retries
            model = self.fallback if backup else self.primary
            if model is None:
                break
            if backup:
                yield "fallback_used", "主模型不可用，已切换备用模型。"
            elif attempt:
                yield "warning", "模型请求暂时失败，正在重试。"
                self.sleep(0.25 * 2 ** (attempt - 1))
            usage.clear()
            if isinstance(model, LangfuseLLM):
                model = model.with_usage(usage)
            sent = False
            try:
                pieces = model.stream(prompt) if stream else (model.invoke(prompt),)
                for piece in pieces:
                    if not piece or (not sent and not piece.strip()):
                        continue
                    sent = True
                    yield "token", piece
                if not sent:
                    raise EmptyAnswer
                return
            except Exception as exc:
                if sent or not retryable(exc):
                    raise ModelUnavailable() from exc
        raise ModelUnavailable()

    def stream_events(
        self,
        prompt: str,
        usage: dict[str, int],
    ) -> Iterator[tuple[str, str]]:
        yield from self._events(prompt, usage, stream=True)

    def answer(self, prompt: str, usage: dict[str, int], notices: list[str]) -> str:
        for event, value in self._events(prompt, usage, stream=False):
            if event == "token":
                return value
            notices.append(event)
        raise ModelUnavailable()

    def invoke(self, prompt: str) -> str:
        return self.answer(prompt, {}, [])

    def stream(self, prompt: str) -> Iterator[str]:
        for event, value in self.stream_events(prompt, {}):
            if event == "token":
                yield value
