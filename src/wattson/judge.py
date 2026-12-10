"""LLM-as-judge: grade an answer against a plain-English rubric."""

import json
import re

import httpx
from pydantic_settings import SettingsConfigDict

from wattson.llm import LLMClient, LLMSettings, Message


class JudgeSettings(LLMSettings):
    """Like LLMSettings, but read from JUDGE_* env vars so the judge can differ."""

    model_config = SettingsConfigDict(
        env_prefix="JUDGE_", env_file=".env", extra="ignore"
    )


JUDGE_PROMPT = """You are a strict examiner checking an AI energy assistant's answer.

QUESTION:
{question}

DATA THE ASSISTANT WAS GIVEN:
{evidence}

ANSWER TO GRADE:
{answer}

RUBRIC (every rule must hold for a pass):
{rubric}

Reply with JSON only, no other text:
{{"pass": true or false, "reason": "one short sentence"}}"""


def describe(exc: httpx.HTTPError) -> str:
    """'HTTP 429' is far more useful than 'HTTPStatusError'."""
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    return exc.__class__.__name__


JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


class Judge:
    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm or LLMClient(settings=JudgeSettings())

    @property
    def model(self) -> str:
        return self.llm.settings.model

    def grade(
        self, question: str, answer: str, evidence: str, rubric: list[str]
    ) -> tuple[bool, str]:
        prompt = JUDGE_PROMPT.format(
            question=question,
            evidence=evidence or "(none)",
            answer=answer,
            rubric="\n".join(f"- {rule}" for rule in rubric),
        )
        reply = self.llm.chat([Message(role="user", content=prompt)]).message.content
        reply = reply or ""

        match = JSON_OBJECT.search(reply)  # tolerate ```json fences or extra words
        try:
            verdict = json.loads(match.group()) if match else {}
            return verdict["pass"] is True, str(verdict.get("reason", ""))
        except (json.JSONDecodeError, KeyError, TypeError):
            return False, f"unreadable judge reply: {reply[:80]!r}"
