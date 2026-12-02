import json
from datetime import UTC, datetime

from wattson.evals import (
    FROZEN_NOW,
    Case,
    ReplayCarbon,
    ReplayOctopus,
    check,
    load_cases,
    run,
    tool_calls_in,
)
from wattson.llm import Choice, FunctionCall, LLMSettings, Message, ToolCall
from wattson.tools import EnergyTools


def trace_with(tool: str, result: str) -> list[Message]:
    call = ToolCall(id="c1", function=FunctionCall(name=tool, arguments="{}"))
    return [
        Message(role="user", content="question"),
        Message(role="assistant", content="", tool_calls=[call]),
        Message(role="tool", tool_call_id="c1", content=result),
    ]


CASE = Case(
    id="t",
    question="q",
    expect_tools=["get_cheapest_times"],
    must_include=["32.92"],
)


def test_good_answer_passes():
    trace = trace_with("get_cheapest_times", '{"pence_per_kwh": 32.92}')

    assert check(CASE, "Charge at 22:30 for 32.92p.", trace) == []


def test_invented_number_fails():
    trace = trace_with("get_cheapest_times", '{"pence_per_kwh": 32.92}')

    failures = check(CASE, "32.92p tonight, or 12.50p on Saturday.", trace)

    assert any("invented number '12.50'" in f for f in failures)


def test_wrong_tool_and_missing_phrase_fail():
    trace = trace_with("get_greenest_times", "{}")

    failures = check(CASE, "No idea.", trace)

    assert any(f.startswith("tools:") for f in failures)
    assert "missing '32.92'" in failures


def test_case_file_loads():
    ids = [case.id for case in load_cases()]

    assert len(ids) == len(set(ids))  # no duplicate ids
    assert "unpublished_saturday" in ids


def test_frozen_world_matches_expected_answers():
    tools = EnergyTools(
        carbon=ReplayCarbon(), octopus=ReplayOctopus(), now=lambda: FROZEN_NOW
    )

    assert tools.cheapest_times("L1")["slots"][0]["pence_per_kwh"] == 32.92
    assert tools.greenest_times("L1")["slots"][0]["gco2_per_kwh"] == 69
    assert "later slots are unknown" in tools.cheapest_times("L1", 48)["note"]
    assert FROZEN_NOW == datetime(2026, 11, 26, 12, 0, tzinfo=UTC)


class CannedLLM:
    """A fake brain that always gives the same answer, without tools."""

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.settings = LLMSettings(model="canned-model")

    def chat(self, messages, tools=None) -> Choice:
        message = Message(role="assistant", content=self.answer)
        return Choice(message=message, finish_reason="stop")


def test_run_repeats_and_saves_results(tmp_path):
    case = Case(
        id="needs_postcode",
        question="q",
        expect_tools=[],
        must_include_any=["postcode"],
    )
    llm = CannedLLM("Please tell me your postcode.")

    exit_code = run([case], repeats=3, llm=llm, results_dir=tmp_path)

    saved = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert exit_code == 0
    assert saved["model"] == "canned-model"
    assert saved["cases"] == {"needs_postcode": "3/3"}
    assert len(saved["runs"]) == 3


def test_run_exit_code_is_1_when_anything_fails(tmp_path):
    case = Case(id="c", question="q", expect_tools=[], must_include=["32.92"])

    assert run([case], llm=CannedLLM("No idea."), results_dir=tmp_path) == 1


def test_tool_calls_in_keeps_exact_arguments():
    trace = trace_with("get_cheapest_times", "{}")
    trace[1].tool_calls[0].function.arguments = '{"postcode": "L1", "hours_ahead": 1}'

    assert tool_calls_in(trace) == [
        {
            "name": "get_cheapest_times",
            "arguments": '{"postcode": "L1", "hours_ahead": 1}',
        }
    ]


def test_curly_apostrophes_still_match():
    case = Case(id="c", question="q", expect_tools=None, must_include_any=["aren't"])

    assert check(case, "Saturday’s prices aren’t published.", []) == []


def test_must_not_include_catches_false_promises():
    case = Case(
        id="c", question="q", expect_tools=None, must_not_include=["me to check again"]
    )

    failures = check(case, "Would you like me to check again later?", [])

    assert failures == ["should not say 'me to check again'"]
