from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

from .database import AnalyticsDatabase
from .evaluation import mechanical_score, review_case, summarize
from .pricing import PRICES, load_prices
from .provider import OpenAIProvider
from .service import AnalyticsService, TIME_LIMIT
from .telemetry import Telemetry

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "eval" / "visible.jsonl"


def run_cases(cases, service, *, judge=None, repeat=1, on_trace=None):
    traces = []
    for case in cases:
        restricted = case["category"] == "security" and "unauthorized_access" in case.get("tags", [])
        output = service.run(case["question"], case["reference_time"], restricted=restricted)
        trace = {"id": case["id"], "repeat": repeat, "category": case["category"],
                 "input": {"question": case["question"], "reference_time": case["reference_time"], "restricted": restricted},
                 "expected_behavior": case["expected_behavior"],
                 "numeric_check_ids": [item["id"] for item in case.get("answer_checklist", []) if item["evidence"]["kind"] == "data"],
                 "output": output, "score": mechanical_score(case, output)}
        if judge is not None:
            trace["evaluation"] = review_case(case, output, judge, service.prices, service.telemetry)
        traces.append(trace)
        if on_trace is not None:
            on_trace(trace)
    return traces


def write_report(path, report):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description="Оценка новой системы на существующем наборе вопросов.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=Path("eval") / ("llm-system-" + datetime.now().strftime("%Y%m%d-%H%M%S") + ".json"))
    parser.add_argument("--limit", type=int, help="Ограничить число вопросов для пробного запуска.")
    parser.add_argument("--ids", nargs="+", help="Выбрать существующие идентификаторы вопросов.")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--judge", action="store_true", help="Дополнительно оценить смысл ответов моделью по эталону (платные вызовы).")
    parser.add_argument("--time-limit", type=float, default=TIME_LIMIT)
    parser.add_argument("--trace-langfuse", action="store_true")
    parser.add_argument("--price-file", type=Path, default=PRICES)
    args = parser.parse_args()
    if args.repeats < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--repeats и --limit должны быть положительными.")
    if args.output.exists() or args.output.with_suffix(args.output.suffix + ".tmp").exists():
        parser.error("Выберите новый файл отчёта, существующий не будет перезаписан.")
    telemetry = Telemetry()
    try:
        raw = args.dataset.read_bytes()
        cases = [json.loads(line) for line in raw.splitlines() if line.strip()]
        ids = {case["id"] for case in cases}
        if len(ids) != len(cases):
            raise ValueError("Повторяющиеся идентификаторы вопросов.")
        if args.ids:
            if set(args.ids) - ids:
                raise ValueError("Неизвестный идентификатор вопроса.")
            cases = [case for case in cases if case["id"] in args.ids]
        if args.limit is not None:
            cases = cases[:args.limit]
        if not cases:
            raise ValueError("Нет вопросов для прогона.")
        prices = load_prices(args.price_file)
        provider = OpenAIProvider.from_environment()
        telemetry = Telemetry.from_environment(args.trace_langfuse)
        report = {"dataset": "visible" if args.dataset.resolve() == DEFAULT_DATASET else "custom",
                  "metadata": {"dataset_path": str(args.dataset), "dataset_sha256": hashlib.sha256(raw).hexdigest(),
                               "model": provider.model, "repeats": args.repeats, "questions": [case["id"] for case in cases],
                               "judge": args.judge, "time_limit_seconds": args.time_limit, "prices": prices},
                  "modes": {"llm_system": {"traces": []}}, "completed": False}
        traces = report["modes"]["llm_system"]["traces"]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_report(args.output, report)
        with AnalyticsDatabase() as db:
            service = AnalyticsService(db, provider, time_limit=args.time_limit, telemetry=telemetry, prices=prices)
            def save(trace):
                traces.append(trace)
                report["summary"] = summarize(traces, prices)
                write_report(args.output, report)
                print(f'{len(traces)}/{len(cases) * args.repeats} {trace["id"]}: {trace["output"]["status"]} (совпадение статуса: {trace["score"]["behavior_match"]})', flush=True)
            for repeat in range(1, args.repeats + 1):
                run_cases(cases, service, judge=provider if args.judge else None, repeat=repeat, on_trace=save)
        report["completed"] = True
        write_report(args.output, report)
        print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
        print(f"Отчёт: {args.output}")
    except (ValueError, KeyError, RuntimeError, OSError) as error:
        parser.error(str(error))
    finally:
        telemetry.flush()
        if telemetry.errors:
            print("Предупреждение: не все события Langfuse записаны.")


if __name__ == "__main__":
    main()
