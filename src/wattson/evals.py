"""Run the golden eval set against the real LLM, in a frozen world.

Usage: uv run python -m wattson.evals [--repeats 3] [--verbose] [--case ID]
"""

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import httpx

from wattson.agent import Agent
from wattson.carbon import RegionalForecastResponse
from wattson.judge import Judge, describe
from wattson.llm import LLMClient, LLMSettings, Message
from wattson.octopus import UnitRate
from wattson.tools import EnergyTools

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures"
CASES = ROOT / "evals" / "cases.json"
RESULTS = ROOT / "evals" / "results"
FROZEN_NOW = datetime(2026, 11, 26, 12, 0, tzinfo=UTC)  # matches the saved data

# Decimals like 32.92, or whole numbers right before "g" like "69 gCO2/kWh"
NUMBER = re.compile(r"\d+\.\d+|\d+(?=\s*g)")


def _check_postcode(postcode: str) -> None:
    """Our frozen world only has Liverpool data."""
    if not postcode.strip().upper().startswith("L"):
        raise ValueError(f"No data for postcode {postcode!r}")


class ReplayCarbon:
    def forecast_48h(self, postcode, start=None):
        _check_postcode(postcode)
        raw = json.loads((FIXTURES / "carbon_fw48h_L1_2026-11-26.json").read_text())
        return RegionalForecastResponse.model_validate(raw).data


class ReplayOctopus:
    def region_for(self, postcode):
        _check_postcode(postcode)
        return "D"

    def agile_rates(self, region, start, end):
        raw = json.loads((FIXTURES / "agile_rates_D_2026-11-26.json").read_text())
        rates = [UnitRate.model_validate(r) for r in raw["results"]]
        return [r for r in rates if r.valid_to > start and r.valid_from < end]


def frozen_tools() -> EnergyTools:
    """Real tool logic, replayed data, stopped clock."""
    return EnergyTools(
        carbon=ReplayCarbon(), octopus=ReplayOctopus(), now=lambda: FROZEN_NOW
    )


@dataclass
class Case:
    id: str
    question: str
    expect_tools: list[str] | None  # exact tools to call; [] = none; None = any
    must_include: list[str] = field(default_factory=list)  # all must appear
    must_include_any: list[str] = field(default_factory=list)  # one must appear
    must_not_include: list[str] = field(default_factory=list)  # none may appear
    rubric: list[str] = field(default_factory=list)  # plain-English rules for a judge


def normalise(text: str) -> str:
    """Lowercase, with curly quotes turned into plain ones ("aren’t" -> "aren't")."""
    return text.lower().replace("\u2019", "'").replace("\u2018", "'")


def tool_calls_in(trace: list[Message]) -> list[dict[str, str]]:
    """Every tool the agent asked for, with the exact arguments it sent."""
    return [
        {"name": call.function.name, "arguments": call.function.arguments}
        for message in trace
        for call in message.tool_calls or []
    ]


def check(
    case: Case, answer: str, trace: list[Message], phrases: bool = True
) -> list[str]:
    """Return a list of failures. An empty list means the case passed.

    phrases=False skips the fuzzy word lists, for cases a judge grades instead.
    """
    failures = []
    text = normalise(answer)

    called = sorted({call["name"] for call in tool_calls_in(trace)})

    if case.expect_tools is not None and called != sorted(case.expect_tools):
        failures.append(f"tools: expected {sorted(case.expect_tools)}, got {called}")

    for phrase in case.must_include:
        if normalise(phrase) not in text:
            failures.append(f"missing {phrase!r}")

    if phrases:
        if case.must_include_any and not any(
            normalise(p) in text for p in case.must_include_any
        ):
            failures.append(f"missing any of {case.must_include_any}")

        for phrase in case.must_not_include:
            if normalise(phrase) in text:
                failures.append(f"should not say {phrase!r}")

    evidence = " ".join(m.content or "" for m in trace if m.role in ("user", "tool"))
    for number in NUMBER.findall(answer):
        if number not in evidence:
            failures.append(f"invented number {number!r} (not in any tool result)")

    return failures


def judge_failures(
    judge: Judge, case: Case, answer: str, trace: list[Message]
) -> list[str]:
    """Ask the judge to grade the answer against the case's rubric."""
    evidence = "\n".join(m.content or "" for m in trace if m.role == "tool")
    try:
        passed, reason = judge.grade(case.question, answer, evidence, case.rubric)
    except httpx.HTTPError as exc:
        return [f"judge unavailable ({describe(exc)})"]  # ungraded is not a pass
    return [] if passed else [f"judge: {reason}"]


def load_cases(path: Path = CASES) -> list[Case]:
    return [Case(**raw) for raw in json.loads(path.read_text())]


def run(
    cases: list[Case],
    repeats: int = 1,
    verbose: bool = False,
    llm: LLMClient | None = None,
    results_dir: Path = RESULTS,
    judge: Judge | None = None,
) -> int:
    """Run every case `repeats` times, print a report and save it as JSON."""
    model = llm.settings.model if llm else LLMSettings().model
    records: list[dict] = []
    pass_counts: dict[str, int] = {}

    for case in cases:
        passes = 0
        for attempt in range(1, repeats + 1):
            agent = Agent(llm=llm, tools=frozen_tools())

            started = time.perf_counter()
            answer = agent.ask(case.question)
            seconds = time.perf_counter() - started

            judged = judge is not None and bool(case.rubric)
            failures = check(case, answer, agent.trace, phrases=not judged)
            if judged:
                failures += judge_failures(judge, case, answer, agent.trace)
            tool_calls = tool_calls_in(agent.trace)
            passes += not failures
            records.append(
                {
                    "case": case.id,
                    "attempt": attempt,
                    "passed": not failures,
                    "failures": failures,
                    "judged": judged,
                    "seconds": round(seconds, 1),
                    "tool_calls": tool_calls,
                    "answer": answer,
                }
            )
            if verbose or failures:
                print(f"    #{attempt} ({seconds:.0f}s): {' '.join(answer.split())}")
                for call in tool_calls:
                    print(f"        tool: {call['name']}({call['arguments']})")
                for failure in failures:
                    print(f"        - {failure}")

        pass_counts[case.id] = passes
        status = "PASS" if passes == repeats else "FLAKY" if passes else "FAIL"
        print(f"[{status}] {case.id}: {passes}/{repeats}")

    total = len(cases) * repeats
    passed = sum(pass_counts.values())
    judge_model = judge.model if judge else None
    print(f"\nModel: {model} | judge: {judge_model} | pass rate: ", end="")
    print(f"{passed}/{total} ({passed / total:.0%})")

    run_at = datetime.now(UTC)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{run_at:%Y-%m-%dT%H%M%S}_{model.replace(':', '-')}.json"
    summary = {
        "model": model,
        "judge_model": judge_model,
        "run_at": run_at.isoformat(timespec="seconds"),
        "repeats": repeats,
        "pass_rate": round(passed / total, 3),
        "cases": {case_id: f"{n}/{repeats}" for case_id, n in pass_counts.items()},
        "runs": records,
    }
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {path.relative_to(path.parents[2])}")

    return 0 if passed == total else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Wattson's golden evals.")
    parser.add_argument("--repeats", type=int, default=1, help="runs per case")
    parser.add_argument("-v", "--verbose", action="store_true", help="show answers")
    parser.add_argument("--case", action="append", help="only run this case id")
    parser.add_argument("--judge", action="store_true", help="grade rubrics by LLM")
    args = parser.parse_args(argv)

    cases = load_cases()
    if args.case:
        cases = [case for case in cases if case.id in args.case]
    judge = Judge() if args.judge else None
    return run(cases, repeats=args.repeats, verbose=args.verbose, judge=judge)


if __name__ == "__main__":
    sys.exit(main())
