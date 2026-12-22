"""Replay a saved router smoke request using only recorded decisions and tool results."""

import argparse
import json
from datetime import datetime
from pathlib import Path

from kt3.engine import Execution, RevenueTask, Session
from kt3.llm_router import RoutingReply, execute_decision, task_fields
from kt3.tools import ToolError


class RecordedExecution(Execution):
    def __init__(self, output):
        super().__init__(None, output["step_budget"], {})
        self.pending = iter(output["steps"][1:])
        self.facts_by_document = {
            (fact["step_index"], fact["doc_id"]): fact
            for fact in output["facts"] if fact["kind"] == "document"
        }
        self.steps = [output["steps"][0]]

    def call(self, kind, inputs, run, serialize):
        event = next(self.pending, None)
        if event is None or event["step"] != kind or event["input"] != inputs:
            raise ValueError(f"Recorded input differs at step {len(self.steps)} ({kind}).")
        self.steps.append(event)
        if "error" in event:
            error = event["error"]
            raise ToolError(error["code"], error["message"])
        if kind == "sql":
            return event["result"]["rows"]
        if kind == "retrieve_documents":
            documents = event["result"]["documents"]
            if not documents:
                return []
            # The router cites only the first document. Older traces keep its text in facts.
            first = documents[0]
            citation = self.facts_by_document[(event["step_index"], first["doc_id"])]
            return [{
                "metadata": first,
                "sections": {citation["section"]: citation["quote"]},
                "path": citation["path"],
            }]
        raise ValueError(f"Unsupported recorded tool: {kind}.")


def replay(case):
    output = case["output"]
    route = output["steps"][0]
    decision = RoutingReply.model_validate({
        "release_version": None, "comparison_days": None, **route["result"],
    })
    execution = RecordedExecution(output)
    session = Session()
    before = output["state"]["before"]
    if before is not None:
        session.revenue_task = RevenueTask(before["period"], before["plan"])
    reference = datetime.fromisoformat(route["input"]["reference_time"])
    result = execute_decision(decision, session, execution, case["question"], reference)
    if next(execution.pending, None) is not None:
        raise ValueError("The workflow left recorded steps unused.")
    if result["status"] != output["status"] or result["reason"] != output["reason"]:
        raise ValueError("Replayed status or reason differs.")
    if task_fields(session.revenue_task) != output["state"]["after"] or execution.facts != output["facts"]:
        raise ValueError("Replayed state or evidence differs.")
    expected = output["answer"]
    actual = result["answer"]
    if isinstance(expected, dict) and isinstance(actual, dict):
        actual = {field: actual[field] for field in expected}
    if actual != expected:
        raise ValueError("Replayed answer fields differ.")
    return {
        "trace_id": output.get("trace_id"),
        "steps": [event["step"] for event in execution.steps],
        "answer": result["answer"],
        "text_matches": result["text"] == output["text"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("smoke_report", type=Path)
    args = parser.parse_args()
    try:
        report = json.loads(args.smoke_report.read_text(encoding="utf-8"))
        results = [replay(case) for case in report["cases"]]
        if not results:
            raise ValueError("The report contains no requests.")
    except (OSError, KeyError, IndexError, ValueError, ToolError) as error:
        parser.exit(1, f"Replay failed: {error}\n")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
