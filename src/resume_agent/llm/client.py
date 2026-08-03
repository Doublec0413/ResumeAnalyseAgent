import asyncio
from collections.abc import Callable
from typing import Any, TypeVar

from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from resume_agent.config import settings

T = TypeVar("T", bound=BaseModel)


class LLMClient:
    def __init__(self):
        self._limit = 0
        self.sem = asyncio.Semaphore(1)

    def _runtime(self):
        cfg = settings()
        if self._limit != cfg.llm_concurrency:
            self._limit = cfg.llm_concurrency
            self.sem = asyncio.Semaphore(self._limit)
        return cfg

    async def structured(
        self,
        role: str,
        model: type[T],
        system: str,
        user: str,
        mock_factory: Callable[[], Any],
        coerce: Callable[[Any], T] | None = None,
    ) -> T:
        cfg = self._runtime()
        if cfg.llm_provider == "mock":
            value = mock_factory()
            return coerce(value) if coerce else model.model_validate(value)

        model_name = cfg.checker_llm if role == "checker" else cfg.primary_llm
        chat = ChatOpenAI(
            model=model_name,
            api_key=cfg.llm_api_key,
            base_url=cfg.llm_base_url or None,
            temperature=0,
            max_retries=0,
            request_timeout=cfg.llm_request_timeout_seconds,
        )
        runnable = chat.with_structured_output(model, method="function_calling")
        async with self.sem:
            last: Exception | None = None
            for delay in (0, 1, 2):
                if delay:
                    await asyncio.sleep(delay)
                try:
                    raw = await asyncio.wait_for(
                        runnable.ainvoke([("system", system), ("user", user)]),
                        timeout=cfg.llm_request_timeout_seconds,
                    )
                    if coerce:
                        return coerce(raw)
                    return model.model_validate(raw)
                except Exception as exc:
                    last = exc
                    # 网络端已经超过明确的单次调用上限时，立即使用本地回退；
                    # 对同一个挂起请求继续重试只会把整批任务额外拖延数分钟。
                    if isinstance(exc, TimeoutError):
                        break
            if coerce is not None:
                # 模型多次格式失败时，用 mock 骨架 + coerce 保证主链路可继续
                return coerce(mock_factory())
            if last is None:
                raise RuntimeError("LLM retry loop exited without a result")
            raise last


llm = LLMClient()
