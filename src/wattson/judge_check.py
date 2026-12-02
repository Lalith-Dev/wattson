"""Test the judge against human labels before trusting it.

Usage: uv run python -m wattson.judge_check
"""

import json
import sys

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


def main() -> int:
    cases = {case.id: case for case in load_cases()}
    labels = json.loads(LABELS.read_text())
    judge = Judge()
    agreed = 0

    for item in labels:
        case = cases[item["case"]]
        judge_pass, reason = judge.grade(
            case.question,
            item["answer"],
            evidence_for(item["tool_calls"]),
            case.rubric,
        )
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

    print(f"\nJudge ({judge.model}) agreed with humans on {agreed}/{len(labels)}")
    return 0 if agreed == len(labels) else 1


if __name__ == "__main__":
    sys.exit(main())
