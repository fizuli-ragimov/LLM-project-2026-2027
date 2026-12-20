"""Check one KT4 route against known results with a live model."""

import argparse
import json
from datetime import datetime
from pathlib import Path

from kt3.engine import Session, month_window
from kt3.llm_router import LLMRouter
from kt3.telemetry import connect_langfuse, load_router_prompt
from kt3.tools import Corpus

RELEASE_QUESTIONS = (
    "Как изменилось общее число обращений в течение 29 дней после релиза 2.0 по сравнению с предыдущими 29 днями?",
    "После обновления 2.0 в поддержку стали писать чаще?",
)


def run_release_smoke(router: LLMRouter, corpus: Corpus) -> dict:
    as_of = datetime.fromisoformat("2026-10-01T12:00:00+03:00")
    expected_windows = [
        {"start": "2026-01-17", "end": "2026-02-14"},
        {"start": "2026-02-15", "end": "2026-03-15"},
    ]
    expected_answer = {"release_date": "2026-02-15", "before": 206, "after": 891}
    cases = []
    for question in RELEASE_QUESTIONS:
        output = router.run(corpus, Session(), question, as_of)
        steps = output["steps"]
        answer = output["answer"] if isinstance(output["answer"], dict) else {}
        passed = (
            output["status"] == "answer"
            and (router.tracer is None or bool(output.get("trace_id")))
            and [step["step"] for step in steps] == ["route_llm", "retrieve_documents", "sql"]
            and steps[0]["result"]["release_version"] == "2.0"
            and "release_2_0" in steps[1]["result"]["ranked_doc_ids"]
            and steps[2]["input"]["template"] == "tickets"
            and steps[2]["input"]["windows"] == expected_windows
            and all(answer.get(key) == value for key, value in expected_answer.items())
        )
        cases.append({
            "question": question, "expected_answer": expected_answer,
            "expected_windows": expected_windows, "passed": passed, "output": output,
        })
    return {"passed": all(item["passed"] for item in cases), "cases": cases}


def run_smoke(router: LLMRouter, corpus: Corpus) -> dict:
    as_of = datetime.fromisoformat("2026-10-01T12:00:00+03:00")
    dialogue = Session()
    cases = (
        ("Какая выручка по тарифу Pro за август 2026 года?", Session(), 8),
        ("Сколько мы заработали на Pro в августе 2026 года?", dialogue, 8),
        ("А за сентябрь?", dialogue, 9),
    )
    expected_amounts = {
        month: corpus.query("revenue", [{**month_window(2026, month), "plan": "pro"}])[0][0]["value"]
        for month in (8, 9)
    }
    results = []
    for question, session, month in cases:
        output = router.run(corpus, session, question, as_of)
        expected_task = {"metric": "revenue", "period": f"2026-{month:02}", "plan": "pro"}
        expected_sql = [{**month_window(2026, month), "plan": "pro"}]
        sql_steps = [step["input"] for step in output["steps"] if step["step"] == "sql"]
        passed = (
            output["status"] == "answer"
            and (router.tracer is None or bool(output.get("trace_id")))
            and output["state"]["after"] == expected_task
            and len(sql_steps) == 1
            and sql_steps[0]["template"] == "revenue"
            and sql_steps[0]["windows"] == expected_sql
            and output["answer"] == expected_amounts[month]
        )
        results.append({
            "question": question, "expected_task": expected_task,
            "expected_amount": expected_amounts[month], "passed": passed, "output": output,
        })
    return {"passed": all(item["passed"] for item in results), "cases": results}


def run_escalation_smoke(router: LLMRouter, corpus: Corpus) -> dict:
    as_of = datetime.fromisoformat("2026-10-01T12:00:00+03:00")
    question = "Сравни выручку по регионам за третий квартал 2026 года."
    output = router.run(corpus, Session(), question, as_of)
    passed = (
        output["status"] == "refuse" and output["reason"] == "unsupported"
        and output["analyst_recommended"] and (router.tracer is None or bool(output.get("trace_id")))
    )
    return {"passed": passed, "cases": [{"question": question, "output": output, "passed": passed}]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    suites = {"revenue": run_smoke, "release": run_release_smoke, "escalation": run_escalation_smoke}
    parser.add_argument("--suite", choices=suites, default="revenue")
    parser.add_argument("--trace-langfuse", action="store_true", help="Export traces for the selected synthetic questions.")
    parser.add_argument("--langfuse-prompt-version", type=int,
                        help="Use and link this exact version of the llm_router text prompt in Langfuse.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path.")
    if args.langfuse_prompt_version is not None and (
        not args.trace_langfuse or args.langfuse_prompt_version < 1
    ):
        parser.error("--langfuse-prompt-version requires --trace-langfuse and a positive version.")
    try:
        router = LLMRouter.from_environment()
        if args.trace_langfuse:
            router.tracer = connect_langfuse()
    except ValueError as error:
        parser.error(str(error))
    if args.langfuse_prompt_version is not None:
        try:
            router.managed_prompt = load_router_prompt(router.tracer, args.langfuse_prompt_version)
        except ValueError as error:
            parser.error(str(error))
        router.prompt = router.managed_prompt.prompt

    corpus = Corpus()
    try:
        report = suites[args.suite](router, corpus)
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2)
            file.write("\n")
    finally:
        corpus.db.close()
        if router.tracer is not None:
            router.tracer.flush()
    for case in report["cases"]:
        output = case["output"]
        print(f"{'OK' if case['passed'] else 'FAIL'}  {case['question']}  {output['text']}")
        if output.get("trace_id"):
            print(f"  Langfuse trace ID: {output['trace_id']}")
    print("PASS" if report["passed"] else "FAIL")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
