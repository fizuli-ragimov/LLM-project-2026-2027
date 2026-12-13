"""Prepare manual answer review and summarize completeness and grounding by mode and repeat."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VISIBLE = ROOT / "eval" / "visible.jsonl"
SUBSTANTIVE = {"answer", "partial_answer"}


def prepare(report: dict) -> dict:
    private = report.get("dataset") == "holdout"
    source = report["records"] if private else list(map(json.loads, VISIBLE.read_text(encoding="utf-8").splitlines()))
    records = {record["id"]: record for record in source}
    comparison = report.get("router_comparison")
    modes = comparison or report["modes"]
    router_metadata = report.get("metadata", {}).get("llm_router", {}) if comparison else {}
    source_case_ids = router_metadata.get("source_case_ids", {})
    rows = []
    for mode, data in modes.items():
        for trace in data["traces"]:
            case_id = trace["id"]
            record = records[source_case_ids.get(case_id, case_id)]
            question = trace.get("input", {}).get("question", record["question"])
            output = trace["output"]
            expected_answer = record["expected_behavior"] in SUBSTANTIVE
            actual_answer = output["status"] in SUBSTANTIVE
            rows.append({
                "mode": mode, "repeat": trace["repeat"], "id": case_id,
                "question": question, "expected_behavior": record["expected_behavior"],
                "gold": record["gold"], "output": output,
                "checklist": [{**item, "passed": None if actual_answer else False}
                              for item in record["answer_checklist"]] if expected_answer else [],
                "claims": None if actual_answer else [],
            })
    return {"dataset": "holdout" if private else "visible", "expected_rows": len(rows), "rows": rows}


def metrics(rows: list[dict]) -> dict:
    expected = issued = complete = checked = supported = correct_behavior = 0
    for row in rows:
        expected_answer = row["expected_behavior"] in SUBSTANTIVE
        actual_answer = row["output"]["status"] in SUBSTANTIVE
        expected += expected_answer
        issued += actual_answer
        correct_behavior += row["output"]["status"] == row["expected_behavior"]
        if not actual_answer:
            continue
        if expected_answer:
            status = [item["passed"] for item in row["checklist"]]
            if not status or any(type(value) is not bool for value in status):
                raise ValueError("An answer has missing checklist decisions.")
            complete += all(status)
        claims = row["claims"]
        if not isinstance(claims, list):
            raise ValueError("An answer has not been reviewed for checkable claims. Use [] only when there are none.")
        for claim in claims:
            if not claim.get("text", "").strip() or type(claim.get("supported")) is not bool:
                raise ValueError("Each claim needs its text and a support decision.")
            if claim["supported"] and not claim.get("evidence"):
                raise ValueError("A supported claim needs a reference to its evidence.")
            supported += claim["supported"]
            checked += 1
    return {"requests": len(rows), "correct_behavior": correct_behavior,
            "completeness_on_expected_answers": fraction(complete, expected),
            "completeness_on_issued_answers": fraction(complete, issued),
            "groundedness": fraction(supported, checked)}


def fraction(passed: int, total: int) -> dict:
    return {"passed": passed, "total": total, "rate": passed / total if total else None}


def summarize(review: dict) -> dict:
    rows = review["rows"]
    keys = {(row["mode"], row["repeat"], row["id"]) for row in rows}
    if not rows or len(rows) != review["expected_rows"] or len(keys) != len(rows):
        raise ValueError("The review has missing or duplicate rows.")
    modes = defaultdict(list)
    for row in rows:
        modes[row["mode"]].append(row)
    results = {}
    for mode, cases in modes.items():
        by_repeat = defaultdict(list)
        for case in cases:
            by_repeat[case["repeat"]].append(case)
        results[mode] = {"overall": metrics(cases),
                         "by_repeat": {repeat: metrics(group) for repeat, group in sorted(by_repeat.items())}}
    return {"dataset": review["dataset"], "modes": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sheet = commands.add_parser("prepare")
    sheet.add_argument("report", type=Path)
    sheet.add_argument("review", type=Path, help="New JSON file for the reviewer to fill out.")
    report = commands.add_parser("summarize")
    report.add_argument("review", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            data = json.loads(args.report.read_text(encoding="utf-8-sig"))
            if data.get("dataset") == "holdout" and args.review.resolve().is_relative_to(ROOT):
                parser.error("Keep the private review file outside the repository.")
            review = prepare(data)
            with args.review.open("x", encoding="utf-8") as target:
                json.dump(review, target, ensure_ascii=False, indent=2)
        else:
            review = json.loads(args.review.read_text(encoding="utf-8-sig"))
            print(json.dumps(summarize(review), indent=2))
    except (OSError, KeyError, TypeError, ValueError) as error:
        if isinstance(error, ValueError) and not isinstance(error, json.JSONDecodeError):
            parser.error(str(error))
        parser.error("Check the input format, the file paths and that the output file is new.")


if __name__ == "__main__":
    main()
