from collections.abc import Iterator
from typing import Any, Protocol

from langfuse import Langfuse
from openai import OpenAI

from .config import Settings

VISITOR_CONTEXT = "Visitor context:\n"


class LLM(Protocol):
    def invoke(self, prompt: str) -> str: ...
    def stream(self, prompt: str) -> Iterator[str]: ...


class Tracer(Protocol):
    def start_generation(self, *, name: str, input: Any) -> Any: ...


class MockLLM:
    def _answer(self, prompt: str) -> str:
        question_line = next(
            (line for line in prompt.splitlines() if line.startswith("Question:")),
            "Question:",
        )
        question = question_line.removeprefix("Question:").strip()
        return f"基于我的资料，对「{question}」的回答是：可以参考我的项目经历与技术栈。"

    def invoke(self, prompt: str) -> str:
        return self._answer(prompt)

    def stream(self, prompt: str) -> Iterator[str]:
        answer = self._answer(prompt)
        for index in range(0, len(answer), 2):
            yield answer[index : index + 2]


class OpenAICompatibleLLM:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        max_tokens: int = 1024,
        *,
        for_memory: bool = False,
    ) -> None:
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        if for_memory:
            # Extraction runs before SSE done, so do not wait for SDK retries.
            self.client = self.client.with_options(timeout=12.0, max_retries=0)
        self.model = model
        self.max_tokens = max_tokens

    def invoke(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content or ""

    def stream(self, prompt: str) -> Iterator[str]:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self.max_tokens,
            stream=True,
        )
        for chunk in response:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta


class LangfuseLLM:
    def __init__(self, llm: LLM, tracer: Tracer | None = None, *, for_memory: bool = False) -> None:
        self.llm = llm
        self.tracer = tracer
        self.for_memory = for_memory

    def _trace_input(self, prompt: str) -> dict[str, str | int]:
        if self.for_memory or prompt.startswith(VISITOR_CONTEXT):
            return {"length": len(prompt)}
        return {"prompt": prompt}

    def invoke(self, prompt: str) -> str:
        if self.tracer is None:
            return self.llm.invoke(prompt)
        generation = self.tracer.start_generation(
            name="memory.extract" if self.for_memory else "llm",
            input=self._trace_input(prompt),
        )
        try:
            output = self.llm.invoke(prompt)
            generation.update(output={"length": len(output)} if self.for_memory else output)
            generation.end()
            return output
        except Exception:
            generation.end(level="ERROR")
            raise

    def stream(self, prompt: str) -> Iterator[str]:
        if self.tracer is None:
            yield from self.llm.stream(prompt)
            return
        generation = self.tracer.start_generation(name="llm", input=self._trace_input(prompt))
        chunks: list[str] = []
        try:
            for token in self.llm.stream(prompt):
                chunks.append(token)
                yield token
            generation.update(output="".join(chunks))
            generation.end()
        except Exception:
            generation.end(level="ERROR")
            raise


def build_langfuse(settings: Settings) -> Langfuse | None:
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        return None
    kwargs: dict[str, str] = {
        "public_key": settings.langfuse_public_key,
        "secret_key": settings.langfuse_secret_key,
    }
    if settings.langfuse_host:
        kwargs["host"] = settings.langfuse_host
    return Langfuse(**kwargs)


def build_llm(settings: Settings, *, for_memory: bool = False) -> LLM:
    if settings.llm_api_key and settings.llm_model:
        return OpenAICompatibleLLM(
            settings.llm_base_url,
            settings.llm_api_key,
            settings.llm_model,
            settings.llm_max_tokens,
            for_memory=for_memory,
        )
    return MockLLM()
