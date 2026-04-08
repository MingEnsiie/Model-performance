from dataclasses import dataclass

import requests


@dataclass(frozen=True)
class OllamaMetrics:
    prompt_tokens: int
    completion_tokens: int
    total_seconds: float
    load_seconds: float
    prompt_eval_seconds: float
    eval_seconds: float
    ttft_seconds: float
    tokens_per_second: float


def _seconds_from_ns(value: int) -> float:
    return value / 1_000_000_000


def build_metrics(payload: dict) -> OllamaMetrics:
    prompt_eval_seconds = _seconds_from_ns(payload.get("prompt_eval_duration", 0))
    load_seconds = _seconds_from_ns(payload.get("load_duration", 0))
    eval_seconds = _seconds_from_ns(payload.get("eval_duration", 0))

    completion_tokens = payload.get("eval_count", 0)
    tokens_per_second = 0.0
    if eval_seconds > 0 and completion_tokens > 0:
        tokens_per_second = completion_tokens / eval_seconds

    return OllamaMetrics(
        prompt_tokens=payload.get("prompt_eval_count", 0),
        completion_tokens=completion_tokens,
        total_seconds=_seconds_from_ns(payload.get("total_duration", 0)),
        load_seconds=load_seconds,
        prompt_eval_seconds=prompt_eval_seconds,
        eval_seconds=eval_seconds,
        ttft_seconds=load_seconds + prompt_eval_seconds,
        tokens_per_second=tokens_per_second,
    )


class OllamaClient:
    def __init__(self, base_url: str = "http://127.0.0.1:11434", timeout: int = 600) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def generate(self, model: str, prompt: str, options: dict | None = None) -> dict:
        response = requests.post(
            f"{self.base_url}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False, "options": options or {}},
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        return {"text": payload.get("response", ""), "metrics": build_metrics(payload)}

    def chat_with_tools(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict],
        options: dict | None = None,
    ) -> dict:
        """Call /api/chat with tool definitions; returns tool_calls list + metrics."""
        response = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": model,
                "messages": messages,
                "tools": tools,
                "stream": False,
                "options": options or {},
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        message = payload.get("message", {})
        return {
            "tool_calls": message.get("tool_calls", []),
            "text": message.get("content", ""),
            "metrics": build_metrics(payload),
        }
