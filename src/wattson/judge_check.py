"""Test the judge against human labels before trusting it.

Usage: uv run python -m wattson.judge_check [--id saturday_09 --id saturday_10]
"""

import argparse
import json
import sys

import httpx

from wattson.agent import Agent
from wattson.evals import ROOT, frozen_tools, load_cases
from wattson.judge import Judge
from wattson.llm import FunctionCall, ToolCall

LABELS = ROOT / "evals" / "judge_labels.json"


def evidence_for(tool_calls: list[dict[str, str]]) -> str:
    """Re-run the recorded tool calls in the frozen world to rebuild the data."""
    agent = Agent(tools=frozen_tools())
    results = []
    for i, call in enumerate(tool_calls):
        tool_call = ToolCall(id=f"call_{i}", function=FunctionCall(**call))
        results.append(json.dumps(agent.run_tool(tool_call)))
    return "\n".join(results)


def describe(exc: httpx.HTTPError) -> str:
    """'HTTP 429' is far more useful than 'HTTPStatusError'."""
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    return exc.__class__.__name__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the judge against labels.")
    parser.add_argument("--id", action="append", help="only check this label id")
    args = parser.parse_args(argv)

    cases = {case.id: case for case in load_cases()}
    labels = json.loads(LABELS.read_text())
    if args.id:
        labels = [item for item in labels if item["id"] in args.id]
    judge = Judge()
    agreed = errors = 0

    for item in labels:
        case = cases[item["case"]]
        try:
            judge_pass, reason = judge.grade(
                case.question,
                item["answer"],
                evidence_for(item["tool_calls"]),
                case.rubric,
            )
        except httpx.HTTPError as exc:  # still failing after retries: skip, go on
            errors += 1
            print(f"[ERROR] {item['id']}: judge unavailable ({describe(exc)})")
            continue
        human = "PASS" if item["human_pass"] else "FAIL"
        verdict = "PASS" if judge_pass else "FAIL"
        same = judge_pass == item["human_pass"]
        agreed += same
        print(
            f"[{'AGREE' if same else 'DISAGREE'}] {item['id']}: human={human} judge={verdict}"
        )
        print(f"    judge: {reason}")
        if not same:
            print(f"    human: {item['why']}")

    graded = len(labels) - errors
    print(f"\nJudge ({judge.model}) agreed with humans on {agreed}/{graded}", end="")
    print(f" ({errors} could not be graded)" if errors else "")
    return 0 if agreed == len(labels) else 1


if __name__ == "__main__":
    sys.exit(main())
