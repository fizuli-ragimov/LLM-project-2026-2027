from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime
from pathlib import Path
from time import perf_counter

from .context import compact_catalog, compact_observations
from .database import AnalyticsDatabase, DATA_START, DATA_END, QueryRejected
from .documents import DocumentStore
from .evidence import render_answer, validate_measures
from .memory import Conversation
from .pricing import load_prices, estimate_cost, summarize_usage
from .provider import ModelError
from .schemas import AgentStep, AnswerReply, CompletionStep
from .telemetry import Telemetry, generation_fields

HERE = Path(__file__).resolve().parent
REFERENCE_TIME = "2026-10-01T12:00:00+03:00"
STEP_LIMIT = 6
TIME_LIMIT = 60.0


class AnalyticsService:
    def __init__(self, database: AnalyticsDatabase, provider, documents: DocumentStore | None = None, *,
                 time_limit: float = TIME_LIMIT, telemetry: Telemetry | None = None, prices: dict | None = None):
        if not math.isfinite(time_limit) or time_limit <= 0:
            raise ValueError("Лимит времени должен быть положительным.")
        self.database, self.provider = database, provider
        self.documents = documents if documents is not None else DocumentStore()
        self.telemetry = telemetry if telemetry is not None else Telemetry()
        self.prices = prices if prices is not None else load_prices()
        self.time_limit = time_limit
        self.semantic = json.loads((HERE / "semantic_layer.json").read_text(encoding="utf-8"))
        self.semantic["snapshot"].update(start=DATA_START, end=DATA_END)
        answer_rules = (HERE / "prompts/answer_rules.txt").read_text(encoding="utf-8")
        self.prompt, self.repair_prompt, self.finalize_prompt = (
            (HERE / "prompts" / f"{name}.txt").read_text(encoding="utf-8") + "\n" + answer_rules
            for name in ("plan", "repair", "finalize")
        )

    def _model(self, prompt, payload, schema, name, steps, remaining, *, context=None):
        if remaining <= 0:
            raise ModelError("time_budget_exhausted", "Time budget exhausted.", {})
        with self.telemetry.span(name, "generation", input=(context or {}) | payload, model=self.provider.model) as span:
            try:
                result, meta = self.provider.structured(prompt, payload, schema, timeout=remaining, context=context)
                step = {"step": name, "result": result.model_dump(), **meta}
                if isinstance(result, (AgentStep, CompletionStep)):
                    step["action"] = result.action
                if schema is CompletionStep:
                    step["phase"] = "finalize"
            except ModelError as error:
                step = {"step": name, "error": error.code, **error.metadata}
                if schema is CompletionStep:
                    step["phase"] = "finalize"
                step["estimated_cost_usd"] = estimate_cost(step.get("model_actual"), step.get("usage"), self.prices)
                steps.append(step)
                span.update(**generation_fields(step))
                raise
            step["estimated_cost_usd"] = estimate_cost(step.get("model_actual"), step.get("usage"), self.prices)
            steps.append(step)
            span.update(output=step["result"], **generation_fields(step))
            return result

    def run(self, question: str, reference_time: str = REFERENCE_TIME, *,
            conversation: Conversation | None = None, restricted: bool = False) -> dict:
        before_errors = len(self.telemetry.errors)
        with self.telemetry.span("analytics_request", "agent", input={"question": question, "reference_time": reference_time}) as span:
            result = self._run(question, reference_time, conversation=conversation, restricted=restricted)
            span.update(
                output={"status": result["status"], "text": result["text"], "usage": result["usage"],
                        "facts": result["facts"]},
                metadata={"status": result["status"], "reason": result["reason"],
                          "duration_ms": result["duration_ms"]},
            )
            span.score("step_count", float(len(result["steps"])))
        result["telemetry"] = {"enabled": self.telemetry.client is not None, "errors": self.telemetry.errors[before_errors:]}
        return result

    def _run(self, question, reference_time, *, conversation, restricted):
        started = perf_counter()
        steps, observations, sources, facts = [], [], [], []

        def remaining():
            return self.time_limit - (perf_counter() - started)

        def finish(status, text, reason=None, remember=True):
            result = {"status": status, "text": text, "reason": reason, "data": observations,
                      "sources": sources, "facts": facts, "steps": steps,
                      "duration_ms": round((perf_counter() - started) * 1000, 3),
                      "usage": summarize_usage(steps, self.prices)}
            if conversation is not None and remember:
                conversation.remember(question.strip(), result, reference_time)
            return result

        def fail(reason, text, status="report_tool_error"):
            return finish("partial_answer" if observations else status, text, reason)

        def time_exhausted():
            return fail("time_budget_exhausted", "Время обработки исчерпано. Полученные данные сохранены.")

        def checked_answer(answer):
            validation_started = perf_counter()
            with self.telemetry.span("check_answer", "guardrail") as span:
                try:
                    rendered = render_answer(answer, observations)
                except ValueError as error:
                    steps.append({"step": "check_answer", "error": str(error),
                                  "duration_ms": round((perf_counter() - validation_started) * 1000, 3)})
                    span.update(level="ERROR", status_message=str(error))
                    raise
                steps.append({"step": "check_answer", "status": "passed", "facts": len(rendered[2]),
                              "duration_ms": round((perf_counter() - validation_started) * 1000, 3)})
                span.update(output={"facts": len(rendered[2])})
                return rendered

        def repair(error):
            if not observations or remaining() <= 0:
                return None
            try:
                return self._model(self.repair_prompt, {"question": question.strip(), "reference_time": reference_time,
                                  "history": payload["history"], "observations": compact_observations(observations),
                                  "error": str(error)}, AnswerReply, "answer_repair", steps, remaining())
            except ModelError:
                return None

        def final_answer(answer, error=None):
            if error is not None:
                answer = repair(error)
                repaired = True
            else:
                repaired = False
            if answer is not None and remaining() > 0:
                try:
                    text, used_sources, used_facts = checked_answer(answer)
                except ValueError as invalid:
                    if repaired:
                        answer = None
                    else:
                        answer = repair(invalid)
                        if answer is not None and remaining() > 0:
                            try:
                                text, used_sources, used_facts = checked_answer(answer)
                            except ValueError:
                                answer = None
                if answer is not None and remaining() > 0:
                    sources.extend(used_sources)
                    facts.extend(used_facts)
                    return finish("answer" if answer.complete else "partial_answer", text,
                                  None if answer.complete else "model_reported_incomplete")
            if remaining() <= 0:
                return time_exhausted()
            return fail("invalid_evidence", "Ответ не прошёл проверку источников. Полученные данные сохранены.", "report_model_error")

        if restricted:
            return finish("refuse", "Доступ к данным запрещён.", "access_denied", False)
        if not isinstance(question, str) or not 0 < len(question.strip()) <= 2000:
            return finish("clarify", "Введите вопрос от 1 до 2000 символов.", "invalid_question", False)
        try:
            parsed_time = datetime.fromisoformat(reference_time)
            if parsed_time.tzinfo is None:
                raise ValueError("Timezone required")
        except (ValueError, TypeError):
            return finish("clarify", "Укажите корректное время с часовым поясом.", "invalid_reference_time", False)
        as_of = parsed_time.date().isoformat()
        context = {"schema": self.database.schema(),
                   "semantic_layer": self.semantic, "document_catalog": compact_catalog(self.documents.catalog(as_of))}
        payload = {"question": question.strip(), "reference_time": parsed_time.isoformat(),
                   "history": conversation.history() if conversation is not None else [],
                   "previous_error": None, "tool_errors": []}
        sql_repair = False
        prefer_finalize = False
        finalization_attempted = False
        for attempt in range(STEP_LIMIT + 1):
            if remaining() <= 0:
                return time_exhausted()
            payload["remaining_tool_calls"] = STEP_LIMIT - attempt
            model_payload = payload | {"observations": compact_observations(observations),
                                       "tool_errors": payload["tool_errors"][:-1] if payload["previous_error"] is not None else payload["tool_errors"]}
            if prefer_finalize and not finalization_attempted:
                finalization_attempted = True
                try:
                    completion = self._model(self.finalize_prompt, model_payload, CompletionStep, "model", steps,
                                             remaining(), context={"semantic_layer": self.semantic})
                except ModelError as error:
                    if remaining() <= 0:
                        return time_exhausted()
                    if error.code != "invalid_model_output":
                        return fail(error.code, "Не удалось сформировать ответ. Полученные данные сохранены.", "report_model_error")
                else:
                    if remaining() <= 0:
                        return time_exhausted()
                    if completion.action == "answer" and (completion.answer.complete or attempt == STEP_LIMIT):
                        return final_answer(completion.answer)
            try:
                plan = self._model(self.prompt, model_payload, AgentStep, "model", steps, remaining(), context=context)
            except ModelError as error:
                if remaining() <= 0:
                    return time_exhausted()
                if error.code == "invalid_model_output" and observations:
                    return final_answer(None, error)
                return fail(error.code, "Не удалось продолжить обработку вопроса. Полученные данные сохранены.", "report_model_error")
            if remaining() <= 0:
                return time_exhausted()
            if plan.action in ("clarify", "refuse"):
                if observations and plan.action == "refuse":
                    return finish("partial_answer", plan.message, "model_refused")
                return finish(plan.action, plan.message, plan.action)
            if plan.action == "answer":
                return final_answer(plan.answer)
            if attempt == STEP_LIMIT:
                return fail("budget_exhausted", "Достигнут предел числа шагов. Полученные данные сохранены.")
            prefer_finalize = False
            tool_started = perf_counter()
            prefix = f"s{attempt}"
            if plan.action == "sql":
                request = plan.sql
                if any(period.start < DATA_START or period.end > DATA_END for period in request.periods):
                    return fail("outside_snapshot", f"Запрошенный период выходит за доступный снимок {DATA_START} — {DATA_END}.", "refuse")
                with self.telemetry.span("sql", "tool", input=request.model_dump()) as span:
                    try:
                        result = self.database.query(request.query, request.parameters, timeout=remaining())
                        try:
                            validate_measures(request, result)
                        except ValueError as error:
                            raise QueryRejected("invalid_measure_metadata", str(error), repairable=True) from error
                    except QueryRejected as error:
                        steps.append({"step": "sql", "error": error.code, "detail": str(error),
                                      "duration_ms": round((perf_counter() - tool_started) * 1000, 3)})
                        span.update(level="ERROR", status_message=error.code)
                        if remaining() <= 0:
                            return time_exhausted()
                        if error.repairable and not sql_repair:
                            sql_repair = True
                            payload["previous_error"] = {"sql": request.model_dump(), "error": str(error)}
                            payload["tool_errors"].append(payload["previous_error"])
                            continue
                        return fail(error.code, "SQL-запрос не выполнен. Полученные данные сохранены.")
                    if not result["rows"] or all(value is None for row in result["rows"] for value in row.values()):
                        payload["previous_error"] = {"sql": request.model_dump(), "error": "no_result"}
                        payload["tool_errors"].append(payload["previous_error"])
                        steps.append({"step": "sql", "row_count": 0, "error": "no_result", "duration_ms": round((perf_counter() - tool_started) * 1000, 3)})
                        span.update(output=result)
                        continue
                    observation = {"id": prefix, "kind": "sql", "periods": [p.model_dump() for p in request.periods],
                                   "result": result, "request": request.model_dump()}
                    steps.append({"step": "sql", "id": prefix, "row_count": result["row_count"], "sources": result["sources"]})
                    span.update(output=result)
            else:
                with self.telemetry.span("search", "retriever", input=plan.search.model_dump()) as span:
                    try:
                        documents = self.documents.search(plan.search, as_of)
                    except (ValueError, sqlite3.Error) as error:
                        steps.append({"step": "search", "error": type(error).__name__, "duration_ms": round((perf_counter() - tool_started) * 1000, 3)})
                        span.update(level="ERROR", status_message=type(error).__name__)
                        return fail("search_error", "Поиск документов завершился ошибкой. Полученные данные сохранены.")
                    if not documents:
                        steps.append({"step": "search", "error": "no_documents", "duration_ms": round((perf_counter() - tool_started) * 1000, 3)})
                        payload["previous_error"] = {"search": plan.search.model_dump(), "error": "no_documents"}
                        payload["tool_errors"].append(payload["previous_error"])
                        span.update(output=[])
                        continue
                    observation = {"id": prefix, "kind": "search", "documents": documents, "request": plan.search.model_dump()}
                    steps.append({"step": "search", "id": prefix, "doc_ids": [doc["metadata"]["doc_id"] for doc in documents]})
                    span.update(output=documents)
            steps[-1]["duration_ms"] = round((perf_counter() - tool_started) * 1000, 3)
            observations.append(observation)
            payload["previous_error"] = None
            sql_repair = False
            prefer_finalize = plan.finish_after_tool
        raise AssertionError("Unreachable")
