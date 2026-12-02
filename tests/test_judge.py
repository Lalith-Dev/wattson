import json

import httpx

from wattson.evals import ROOT, load_cases
from wattson.judge import Judge, JudgeSettings
from wattson.judge_check import LABELS, evidence_for, main
from wattson.llm import Choice, LLMSettings, Message


class CannedLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.settings = LLMSettings(model="canned-judge")
        self.prompts: list[str] = []

    def chat(self, messages, tools=None) -> Choice:
        self.prompts.append(messages[-1].content)
        return Choice(
            message=Message(role="assistant", content=self.reply), finish_reason="stop"
        )


def grade(reply: str) -> tuple[bool, str]:
    return Judge(llm=CannedLLM(reply)).grade("q", "a", "data", ["rule one"])


def test_reads_plain_json():
    assert grade('{"pass": true, "reason": "fine"}') == (True, "fine")


def test_reads_json_inside_code_fences():
    assert grade('```json\n{"pass": false, "reason": "promised a reminder"}\n```') == (
        False,
        "promised a reminder",
    )


def test_string_false_is_not_a_pass():
    passed, _ = grade('{"pass": "false", "reason": "tricky"}')

    assert passed is False  # bool("false") would be True!


def test_unreadable_reply_fails_safely():
    passed, reason = grade("I think it is mostly fine")

    assert passed is False
    assert "unreadable" in reason


def test_prompt_contains_rubric_and_answer():
    llm = CannedLLM('{"pass": true, "reason": "ok"}')
    Judge(llm=llm).grade("Saturday?", "Not published yet.", "{}", ["Say it plainly."])

    assert "- Say it plainly." in llm.prompts[0]
    assert "Not published yet." in llm.prompts[0]


def test_judge_settings_use_their_own_env_prefix(monkeypatch):
    monkeypatch.setenv("JUDGE_MODEL", "llama-3.3-70b")

    assert JudgeSettings().model == "llama-3.3-70b"


def test_labels_file_is_consistent():
    labels = json.loads(LABELS.read_text())
    cases = {case.id: case for case in load_cases()}

    assert LABELS.parent == ROOT / "evals"
    for item in labels:
        assert cases[item["case"]].rubric, "a labelled case needs a rubric"
        assert isinstance(item["human_pass"], bool)


def test_evidence_is_rebuilt_from_the_frozen_world():
    evidence = evidence_for(
        [{"name": "get_cheapest_times", "arguments": '{"postcode": "L1"}'}]
    )

    assert "32.92" in evidence
    assert "4pm" in evidence


def test_judge_check_keeps_going_when_the_judge_is_down(monkeypatch, capsys):
    def unavailable(self, *args, **kwargs):
        raise httpx.ReadTimeout("google is busy")

    monkeypatch.setattr(Judge, "grade", unavailable)

    exit_code = main([])

    output = capsys.readouterr().out
    assert exit_code == 1
    assert output.count("[ERROR]") == len(json.loads(LABELS.read_text()))
    assert "could not be graded" in output


def test_judge_check_can_run_selected_ids(monkeypatch, capsys):
    request = httpx.Request("POST", "https://example.test")

    def rate_limited(self, *args, **kwargs):
        response = httpx.Response(429, request=request)
        raise httpx.HTTPStatusError("busy", request=request, response=response)

    monkeypatch.setattr(Judge, "grade", rate_limited)

    main(["--id", "saturday_10"])

    output = capsys.readouterr().out
    assert output.count("[ERROR]") == 1
    assert "saturday_10: judge unavailable (HTTP 429)" in output
