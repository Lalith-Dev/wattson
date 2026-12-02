"""A small client for any OpenAI-compatible chat API (Ollama, Groq, Gemini...)."""

import json
import time
from collections.abc import Callable
from typing import Any, Literal

import httpx
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

RETRYABLE_STATUS = {429, 500, 502, 503, 504}  # busy or temporarily broken


def wait_seconds(response: httpx.Response, attempt: int) -> float:
    """Honour the server's Retry-After header, else back off 1s, 2s, 4s..."""
    retry_after = response.headers.get("Retry-After", "")
    seconds = float(retry_after) if retry_after.isdigit() else 2**attempt
    return min(seconds, 60)


class LLMSettings(BaseSettings):
    """Read from env vars LLM_BASE_URL, LLM_MODEL, LLM_API_KEY (or a .env file)."""

    model_config = SettingsConfigDict(
        env_prefix="LLM_", env_file=".env", extra="ignore"
    )

    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen3:8b"
    api_key: str = "ollama"  # Ollama ignores it; hosted providers need a real key
    timeout: float = 120.0  # local models can be slow, especially while "thinking"


class FunctionCall(BaseModel):
    name: str
    arguments: str  # a JSON *string*, not a dict

    def parsed_arguments(self) -> dict[str, Any]:
        return json.loads(self.arguments) if self.arguments else {}


class ToolCall(BaseModel):
    id: str
    type: Literal["function"] = "function"
    function: FunctionCall


class Message(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    reasoning: str | None = None  # the model's "thinking"; we never send it back
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None  # links a tool result to the call it answers


class Choice(BaseModel):
    message: Message
    finish_reason: str  # "stop" = final answer, "tool_calls" = wants a tool run


class ChatResponse(BaseModel):
    choices: list[Choice]


class LLMClient:
    def __init__(
        self,
        settings: LLMSettings | None = None,
        http: httpx.Client | None = None,
        max_retries: int = 3,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings or LLMSettings()
        self._http = http or httpx.Client(
            base_url=self.settings.base_url,
            timeout=self.settings.timeout,
        )
        self.max_retries = max_retries
        self._sleep = sleep

    def chat(self, messages: list[Message], tools: list[dict] | None = None) -> Choice:
        payload: dict[str, Any] = {
            "model": self.settings.model,
            "messages": [
                m.model_dump(exclude_none=True, exclude={"reasoning"}) for m in messages
            ],
        }
        if tools:
            payload["tools"] = tools

        headers = {"Authorization": f"Bearer {self.settings.api_key}"}
        for attempt in range(self.max_retries + 1):
            last_try = attempt == self.max_retries
            try:
                response = self._http.post(
                    "/chat/completions", json=payload, headers=headers
                )
            except httpx.TransportError:  # timed out or connection dropped
                if last_try:
                    raise
                self._sleep(2**attempt)
                continue

            if response.status_code in RETRYABLE_STATUS and not last_try:
                self._sleep(wait_seconds(response, attempt))
                continue

            response.raise_for_status()  # 401, 404... are not worth retrying
            return ChatResponse.model_validate(response.json()).choices[0]

        raise RuntimeError("unreachable")  # the loop always returns or raises
