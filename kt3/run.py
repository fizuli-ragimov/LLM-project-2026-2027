from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sqlite3
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from time import perf_counter, process_time
from uuid import uuid4

from numpy import percentile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

from build_eval import GroundTruth
from score_answers import SUPPORTED_PROFILES, score_answer, summarize_answers
from score_steps import corpus_document_keys, score_trace
from validate_eval import validate_record
from kt3.engine import MAX_STEPS, Session, run_turn
from kt3.tools import CORPUS, Corpus

HERE = Path(__file__).resolve().parent
VISIBLE_FILE = ROOT / "eval" / "visible.jsonl"
ROUTER_PARAPHRASES_FILE = ROOT / "eval" / "router_paraphrases.json"
REFERENCE_TIME = "2026-10-01T12:00:00+03:00"
MODES = ("baseline", "system")
LLM_MODE = "llm_baseline"
ROUTER_MODE = "llm_router"


def input_digest(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(b"\0")
        # Use canonical line endings for the same snapshot on Windows and Linux.
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
        digest.update(b"\0")
    return digest.hexdigest()


def load_holdout(path: Path, expected_sha256: str, visible: list[dict]) -> list[dict]:
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_sha256.lower():
        raise ValueError("The holdout SHA-256 differs from the frozen fingerprint.")
    records = [json.loads(line) for line in content.decode("utf-8-sig").splitlines() if line.strip()]
    if len(records) != 15:
        raise ValueError("Expected 15 holdout records.")
    truth = GroundTruth()
    ids = {record["id"] for record in visible}
    questions = {" ".join(record["question"].casefold().split()) for record in visible}
    for index, record in enumerate(records, start=1):
        if validate_record(record, truth, split="holdout"):
            raise ValueError(f"Holdout record {index} does not match the eval schema or corpus.")
        if "score_profile" in record and record["score_profile"] not in SUPPORTED_PROFILES:
            raise ValueError(f"Holdout record {index} has an unknown answer scoring profile.")
        question = " ".join(record["question"].casefold().split())
        if record["id"] in ids or question in questions:
            raise ValueError(f"Holdout record {index} duplicates an ID or question.")
        ids.add(record["id"])
        questions.add(question)
    return records


def quantiles(milliseconds: list[float]) -> dict:
    p50, p95 = percentile(milliseconds, [50, 95], method="inverted_cdf")
    return {"p50_ms": float(p50), "p95_ms": float(p95)}


def measure(corpus: Corpus, mode: str, session: Session, question: str, reference: str, rate: float,
            *, llm_runner=None, router=None, **options) -> dict:
    cpu_start = process_time()
    if mode == ROUTER_MODE:
        if router is None:
            raise ValueError("LLM router is required for llm_router mode.")
        result = router.run(corpus, session, question, datetime.fromisoformat(reference), **options)
    elif mode == LLM_MODE:
        if llm_runner is None:
            raise ValueError("LLM runner is required for llm_baseline mode.")
        result = llm_runner.run(session, question, datetime.fromisoformat(reference),
                                restricted=options.get("restricted", False))
    else:
        result = run_turn(corpus, mode, session, question, datetime.fromisoformat(reference), **options)
    cpu_seconds = process_time() - cpu_start
    return {
        **result, "cpu_seconds": cpu_seconds,
        "model_cost_usd": result.get("model_cost_usd", 0.0),
        "estimated_cpu_cost_usd": cpu_seconds * rate / 3600,
    }


def translate_for_eval(record: dict, result: dict) -> dict:
    # Evaluation runs after the request. Tool steps are matched in order within their type.
    next_index = {}
    steps = []
    for step in result["steps"]:
        if "error" in step:
            continue
        kind = step["step"]
        for index in range(next_index.get(kind, 0), len(record["expected_steps"])):
            expected = record["expected_steps"][index]
            if expected["step"] != kind:
                continue
            mapped = {"step_index": index, "step": kind, "result": step["result"]}
            if "scope" in expected:
                # The prototype has no multi-window retrieval route. Do not assign
                # an unscoped result to an arbitrary month.
                continue
            steps.append(mapped)
            next_index[kind] = index + 1
            break
    return {"id": record["id"], "steps": steps}


def subset(expected, actual) -> bool:
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            key in actual and subset(value, actual[key]) for key, value in expected.items()
        )
    return expected == actual


def check_turn(result: dict, expected: dict) -> list[str]:
    checks = {
        "status": result["status"],
        "reason": result["reason"],
        "order": [f"{step['step']}:{step.get('error', {}).get('code', 'ok')}" for step in result["steps"]],
        "answer": result["answer"],
        "user_corrected": result["state"]["user_corrected"],
    }
    sql = next((step for step in result["steps"] if step["step"] == "sql"), None)
    calculator_step = next((step for step in result["steps"] if step["step"] == "calculate"), None)
    if sql:
        checks["sql_start"] = sql["input"]["windows"][0]["start"]
    if sql and calculator_step and "result" in sql:
        checks["calculator_from_sql"] = calculator_step["input"]["inputs"] == sql["result"]["rows"]
    checks["missing_answer_fields"] = expected.get("missing_answer_fields", []) if all(
        not isinstance(result["answer"], dict) or key not in result["answer"]
        for key in expected.get("missing_answer_fields", [])
    ) else None
    return [key for key, value in expected.items() if key not in checks or not subset(value, checks[key])]


def scenarios(corpus: Corpus, mode: str, cases: list[dict], rate: float) -> list[dict]:
    results = []
    for case in cases:
        session = Session()
        turns = []
        for turn in case["turns"]:
            output = measure(
                corpus, mode, session, turn["question"], turn.get("reference_time", REFERENCE_TIME), rate,
                step_limit=turn.get("step_limit", MAX_STEPS), fault=turn.get("fault"),
            )
            failures = check_turn(output, turn["expect"])
            turns.append({"input": turn, "output": output, "failed_checks": failures})
        results.append({"id": case["id"], "passed": all(not turn["failed_checks"] for turn in turns), "turns": turns})
    return results


def summarize(entries: list[dict]) -> dict:
    step_scores = [step for item in entries for step in item["step_eval"]]
    totals = {}
    for kind in ("sql", "retrieve_documents", "calculate"):
        steps = [step for step in step_scores if step["step"] == kind]
        if kind == "retrieve_documents":
            matched, expected = sum(step["hits"] for step in steps), sum(step["required"] for step in steps)
        else:
            matched, expected = sum(step["correct"] for step in steps), len(steps)
        totals[kind] = {"matched": matched, "expected": expected}
    counts = Counter(item["output"]["status"] for item in entries)
    model_costs = [item["output"]["model_cost_usd"] for item in entries]
    unknown_cost_count = model_costs.count(None)
    return {
        "runs": len(entries), "behavior_matches": sum(item["behavior_matches"] for item in entries),
        "outcomes": dict(counts), "tool_metrics": totals,
        "answer_metrics": summarize_answers(entries),
        "latency": quantiles([item["output"]["duration_ms"] for item in entries]),
        "model_cost_usd": None if unknown_cost_count else sum(model_costs),
        "known_model_cost_usd": sum(cost for cost in model_costs if cost is not None),
        "unknown_model_cost_count": unknown_cost_count,
        "cpu_seconds": sum(item["output"]["cpu_seconds"] for item in entries),
        "estimated_cpu_cost_usd": sum(item["output"]["estimated_cpu_cost_usd"] for item in entries),
    }


def evaluate(corpus: Corpus, mode: str, records: list[dict], repeats: int, rate: float, *,
             llm_runner=None, router=None, trace_context: dict | None = None) -> dict:
    document_keys = corpus_document_keys()
    entries = []
    for repeat in range(1, repeats + 1):
        for record in records:
            trace_options = {}
            if trace_context is not None:
                trace_options["trace_context"] = {**trace_context, "eval_id": record["id"], "repeat": repeat}
            # Apply the simulated environment without passing the rubric to the runtime.
            if record.get("simulated_conditions", {}).get("payments_database") == "unavailable":
                trace_options["fault"] = {"sql": MAX_STEPS}
            output = measure(
                corpus, mode, Session(), record["question"], record["reference_time"], rate,
                llm_runner=llm_runner, router=router, **trace_options,
            )
            step_eval = score_trace(record, translate_for_eval(record, output), document_keys)
            entries.append({
                "id": record["id"], "repeat": repeat,
                "input": {"question": record["question"], "reference_time": record["reference_time"]},
                "expected_behavior": record["expected_behavior"],
                "behavior_matches": output["status"] == record["expected_behavior"],
                "output": output, "step_eval": step_eval,
                "answer_eval": score_answer(record, output),
            })
    return {
        "summary": summarize(entries), "by_repeat": [
            summarize([entry for entry in entries if entry["repeat"] == repeat]) for repeat in range(1, repeats + 1)
        ],
        "traces": entries,
    }


def summarize_request_telemetry(entries: list[dict]) -> dict:
    outputs = [entry["output"] for entry in entries]
    request_count = len(outputs)
    ttft = [output["ttft_ms"] for output in outputs if output["ttft_ms"] is not None]
    steps = [step for output in outputs for step in output["steps"] if step["step"] != "route_llm"]
    step_counts = [len(output["steps"]) for output in outputs]
    costs = [output["model_cost_usd"] for output in outputs]
    known_costs = [cost for cost in costs if cost is not None]
    return {
        "request_count": request_count,
        "trace_id_count": sum(bool(output.get("trace_id")) for output in outputs),
        "e2e": quantiles([output["duration_ms"] for output in outputs]),
        "ttft": {"measured_count": len(ttft), **(quantiles(ttft) if ttft else {"p50_ms": None, "p95_ms": None})},
        "mean_model_cost_usd_per_request": sum(known_costs) / request_count if len(known_costs) == request_count else None,
        "unknown_cost_count": request_count - len(known_costs),
        "refusal_rate": sum(output["status"] == "refuse" for output in outputs) / request_count,
        "analyst_recommendation_rate": sum(output["analyst_recommended"] for output in outputs) / request_count,
        "tool_calls": len(steps),
        "tool_errors": sum("error" in step for step in steps),
        "tool_error_rate": sum("error" in step for step in steps) / len(steps) if steps else None,
        "mean_steps": sum(step_counts) / request_count,
        "steps_distribution": dict(sorted(Counter(step_counts).items())),
        "p95_steps": sorted(step_counts)[math.ceil(request_count * 0.95) - 1],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run baseline and system on the frozen visible eval and KT3 scenarios.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cpu-hour-usd", type=float, default=0.05, help="Assumed CPU-hour cost for an estimate.")
    parser.add_argument("--include-llm", action="store_true", help="Also run the paid OpenAI LLM baseline.")
    parser.add_argument("--llm-limit", type=int, help="Run the LLM baseline on the first N visible examples.")
    parser.add_argument("--llm-repeats", type=int, help="Repeat count for the LLM baseline. Defaults to --repeats.")
    parser.add_argument("--include-llm-router", action="store_true",
                        help="Also compare the rules with the paid LLM router.")
    parser.add_argument("--trace-langfuse", action="store_true",
                        help="Export public LLM router requests to Langfuse (kt4-eval).")
    parser.add_argument("--langfuse-prompt-version", type=int,
                        help="Use and link this exact version of the llm_router text prompt in Langfuse.")
    router_selection = parser.add_mutually_exclusive_group()
    router_selection.add_argument("--router-case", action="append", metavar="ID",
                                  help="Visible question ID. Repeat to select multiple questions.")
    router_selection.add_argument("--router-paraphrases", action="store_true",
                                  help="Compare on the versioned paraphrases of visible questions.")
    router_selection.add_argument("--router-all-visible", action="store_true",
                                  help="Compare on all 45 visible questions.")
    parser.add_argument("--holdout", type=Path, help="Private JSONL with 15 frozen questions.")
    parser.add_argument("--holdout-sha256", help="SHA-256 recorded when the private file was frozen.")
    parser.add_argument("--holdout-review-output", type=Path,
                        help="New local file outside the repository for private manual review.")
    args = parser.parse_args()
    if not 1 <= args.repeats <= 10 or not math.isfinite(args.cpu_hour_usd) or args.cpu_hour_usd < 0:
        parser.error("Expected 1-10 repeats and a finite nonnegative CPU-hour rate.")
    if args.llm_repeats is not None and not 1 <= args.llm_repeats <= 10:
        parser.error("Expected 1-10 LLM repeats.")
    if args.llm_limit is not None and not 1 <= args.llm_limit <= 45:
        parser.error("Expected an LLM limit from 1 to 45.")
    records = [json.loads(line) for line in VISIBLE_FILE.read_text(encoding="utf-8").splitlines()]
    if len(records) != 45 or {record["split"] for record in records} != {"visible"}:
        parser.error("Expected 45 visible records.")
    if bool(args.holdout) != bool(args.holdout_sha256):
        parser.error("Use --holdout and --holdout-sha256 together.")
    if args.holdout_review_output is not None:
        review_path = args.holdout_review_output.resolve()
        if not args.holdout or review_path.is_relative_to(ROOT) or review_path == args.output.resolve():
            parser.error("The holdout review needs a separate private file outside the repository.")
        if review_path.exists() or not review_path.parent.is_dir():
            parser.error("Use an existing private directory and a new holdout review filename.")
    router_selection_requested = args.router_case or args.router_paraphrases or args.router_all_visible
    if router_selection_requested and not args.include_llm_router:
        parser.error("Use router selection options with --include-llm-router.")
    if args.include_llm_router and not (router_selection_requested or args.holdout):
        parser.error("Select visible questions, paraphrases, or provide a frozen holdout.")
    if args.trace_langfuse and not args.include_llm_router:
        parser.error("--trace-langfuse requires --include-llm-router.")
    if args.langfuse_prompt_version is not None and (
        not args.trace_langfuse or args.langfuse_prompt_version < 1
    ):
        parser.error("--langfuse-prompt-version requires --trace-langfuse and a positive version.")
    holdout_records = []
    if args.holdout:
        if args.output.resolve() in {args.holdout.resolve(), (HERE / "results.json").resolve()}:
            parser.error("Use a separate output file for holdout results.")
        try:
            holdout_records = load_holdout(args.holdout, args.holdout_sha256, records)
        except (OSError, KeyError, TypeError, ValueError):
            # Parsing errors can contain private case text.
            parser.error("Holdout could not be validated. Check the frozen hash, schema, corpus and duplicates.")
    router_records = []
    router_eval_file = VISIBLE_FILE
    if args.include_llm_router:
        by_id = {record["id"]: record for record in records}
        if args.router_paraphrases:
            router_eval_file = ROUTER_PARAPHRASES_FILE
            paraphrases = json.loads(router_eval_file.read_text(encoding="utf-8"))
            router_records = [
                {**by_id[case["source_case_id"]], **case}
                for case in paraphrases
            ]
        elif args.router_case:
            if len(set(args.router_case)) != len(args.router_case) or set(args.router_case) - by_id.keys():
                parser.error("Router cases must be distinct IDs of visible questions.")
            router_records = [by_id[case_id] for case_id in args.router_case]
        else:
            router_records = records
        if args.output.resolve() == (HERE / "results.json").resolve():
            parser.error("Use a separate output file for the experimental router.")
    case_file = HERE / "scenarios.json"
    cases = json.loads(case_file.read_text(encoding="utf-8-sig"))
    llm_runner = None
    router = None
    if args.include_llm:
        try:
            from kt3.llm_baseline import LLMBaselineRunner
            llm_runner = LLMBaselineRunner.from_environment()
        except ValueError as error:
            parser.error(str(error))
    if args.include_llm_router:
        try:
            from kt3.llm_router import LLMRouter
            router = LLMRouter.from_environment()
            if args.trace_langfuse:
                from kt3.telemetry import connect_langfuse, load_router_prompt

                router.tracer = connect_langfuse(environment="kt4-eval")
                if args.langfuse_prompt_version is not None:
                    router.managed_prompt = load_router_prompt(router.tracer, args.langfuse_prompt_version)
                    router.prompt = router.managed_prompt.prompt
        except ValueError as error:
            parser.error(str(error))
    clocks = (perf_counter(), process_time())
    corpus = Corpus()
    report = {
        "metadata": {
            "engine": "deterministic_rules_and_sql", "model": None, "prompts": [],
            "temperature": None, "seed": None, "per_case_step_limit": MAX_STEPS,
            "repeats": args.repeats, "eval_version": records[0]["eval_version"],
            "eval_sha256": input_digest([VISIBLE_FILE]),
            "scenarios_sha256": input_digest([case_file]),
            "corpus_sha256": input_digest(list((CORPUS / "tables").glob("*.csv")) + list((CORPUS / "documents").rglob("*.md"))),
            "code_sha256": input_digest(list(HERE.glob("*.py")) + [
                ROOT / "eval" / "score_steps.py", ROOT / "eval" / "score_answers.py",
                ROOT / "eval" / "validate_eval.py",
            ]),
            "python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
            "architecture": platform.machine(), "os": platform.system(),
            "cpu_hour_usd_estimate": args.cpu_hour_usd,
        },
        "setup": {"wall_ms": round((perf_counter() - clocks[0]) * 1000, 3), "cpu_seconds": process_time() - clocks[1]},
        "modes": {},
    }
    for mode in MODES:
        data = evaluate(corpus, mode, records, args.repeats, args.cpu_hour_usd)
        data["scenarios"] = scenarios(corpus, mode, cases, args.cpu_hour_usd)
        data["summary"]["scenarios_passed"] = sum(case["passed"] for case in data["scenarios"])
        report["modes"][mode] = data
    if llm_runner is not None:
        llm_records = records[:args.llm_limit] if args.llm_limit is not None else records
        llm_repeats = args.llm_repeats if args.llm_repeats is not None else args.repeats
        data = evaluate(
            corpus, LLM_MODE, llm_records, llm_repeats, args.cpu_hour_usd,
            llm_runner=llm_runner,
        )
        data["summary"]["eval_records"] = len(llm_records)
        data["summary"]["scenarios_passed"] = None
        data["scenarios"] = []
        report["modes"][LLM_MODE] = data
        report["metadata"]["llm_baseline"] = {
            **llm_runner.metadata(),
            "eval_records": len(llm_records),
            "repeats": llm_repeats,
        }
    if router is not None:
        eval_set = "visible_paraphrases" if args.router_paraphrases else "visible"
        trace_context = None
        comparison = {"system": evaluate(corpus, "system", router_records, args.repeats, args.cpu_hour_usd)}
        if args.trace_langfuse:
            trace_context = {"dataset": eval_set, "eval_run_id": uuid4().hex}
        try:
            comparison[ROUTER_MODE] = evaluate(
                corpus, ROUTER_MODE, router_records, args.repeats, args.cpu_hour_usd,
                router=router, trace_context=trace_context,
            )
        finally:
            if args.trace_langfuse:
                tracer = router.tracer
                router.tracer = None
                tracer.flush()
        report["router_comparison"] = comparison
        report["metadata"][ROUTER_MODE] = {
            **router.metadata(),
            "case_ids": [record["id"] for record in router_records],
            "repeats": args.repeats,
            "eval_set": eval_set,
            "eval_sha256": input_digest(list({VISIBLE_FILE, router_eval_file})),
        }
        if trace_context is not None:
            report["telemetry"] = {
                "environment": "kt4-eval", **trace_context,
                **summarize_request_telemetry(comparison[ROUTER_MODE]["traces"]),
            }
        if args.router_paraphrases:
            report["metadata"][ROUTER_MODE]["source_case_ids"] = {
                record["id"]: record["source_case_id"] for record in router_records
            }
    if holdout_records:
        report["metadata"]["holdout"] = {"cases": len(holdout_records), "sha256": args.holdout_sha256.lower()}
        report["holdout"] = {}
        private_traces = {}
        holdout_modes = (*MODES, ROUTER_MODE) if router is not None else MODES
        for mode in holdout_modes:
            data = evaluate(corpus, mode, holdout_records, args.repeats, args.cpu_hour_usd, router=router)
            report["holdout"][mode] = {"summary": data["summary"], "by_repeat": data["by_repeat"]}
            if args.holdout_review_output is not None:
                private_traces[mode] = {"traces": data["traces"]}
        if args.holdout_review_output is not None:
            with open(review_path, "x", encoding="utf-8", opener=lambda path, flags: os.open(path, flags, 0o600)) as private_file:
                json.dump({"dataset": "holdout", "sha256": args.holdout_sha256.lower(),
                           "records": holdout_records, "modes": private_traces}, private_file, ensure_ascii=False)
    report["run_wall_ms"] = round((perf_counter() - clocks[0]) * 1000, 3)
    report["run_cpu_seconds"] = process_time() - clocks[1]
    report["run_estimated_cpu_cost_usd"] = report["run_cpu_seconds"] * args.cpu_hour_usd / 3600
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({mode: data["summary"] for mode, data in report["modes"].items()}, indent=2))
    if router is not None:
        print(json.dumps({"router_comparison": {
            mode: data["summary"] for mode, data in comparison.items()
        }}, indent=2))
    if holdout_records:
        print(json.dumps({"holdout": {
            mode: data["summary"] for mode, data in report["holdout"].items()
        }}, indent=2))
    for case in report["modes"]["system"]["scenarios"]:
        print(case["id"], "PASS" if case["passed"] else [turn["failed_checks"] for turn in case["turns"]])
    return 0 if all(case["passed"] for case in report["modes"]["system"]["scenarios"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())

