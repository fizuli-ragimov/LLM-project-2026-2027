from __future__ import annotations

import re
from calendar import monthrange
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict

from kt3.engine import ACCESS_DENIED, MAX_STEPS, Execution, Session, cite, date_window, record_rows, response
from kt3.llm_baseline import MODEL, sha256_text
from kt3.llm_router import structured_step
from kt3.text_to_sql import select_support
from kt3.tools import DATA_END, DATA_START, Corpus, ToolError


PROMPT_FILE = Path(__file__).parent / "prompts" / "llm_planner_v2.txt"
MAX_OUTPUT_TOKENS = 1600
Tariff = Literal["basic", "pro", "enterprise"]
PRICE = re.compile(r"стоимость составляет ([0-9][0-9 \u00a0]*) рублей за одну лицензию в месяц", re.IGNORECASE)
METRIC_LABELS = {
    "revenue": "Признанная выручка", "tickets": "Число обращений",
    "new_paying": "Новые платящие клиенты", "refund_amount": "Сумма возвратов",
}


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TariffPrice(Parameters):
    tool: Literal["tariff_price"]
    plan: Tariff
    on_date: date | None
    include_previous: bool


class DocumentSearch(Parameters):
    tool: Literal["find_documents"]
    query: str
    kind: Literal["tariff", "policy", "release_note"]
    plan: Tariff | None
    section: str | None
    version: str | None


class MetricQuery(Parameters):
    tool: Literal["query_metric"]
    metric: Literal["revenue", "tickets", "new_paying", "refund_amount"]
    start: date
    end: date
    plan: Tariff | None


class SupportSQL(Parameters):
    tool: Literal["text_to_sql"]
    sql: str


class ValueRef(Parameters):
    step: int
    field: Literal["price", "previous_price", "value"]


class CalculateChange(Parameters):
    tool: Literal["calculate_change"]
    before: ValueRef
    after: ValueRef


PlanStep = TariffPrice | DocumentSearch | MetricQuery | CalculateChange | SupportSQL


class ToolPlan(Parameters):
    status: Literal["answer", "partial_answer", "clarify", "refuse"]
    steps: list[PlanStep]
    clarification: str | None


def validate_plan(plan: ToolPlan) -> None:
    has_steps = plan.status in {"answer", "partial_answer"}
    if has_steps != bool(plan.steps) or len(plan.steps) > MAX_STEPS:
        raise ToolError("invalid_plan", "Модель вернула некорректное число шагов.")
    for index, step in enumerate(plan.steps, start=1):
        if isinstance(step, MetricQuery) and step.plan and step.metric != "revenue":
            raise ToolError("invalid_plan", "Фильтр по тарифу доступен для выручки.")
        if isinstance(step, DocumentSearch) and step.plan and step.kind != "tariff":
            raise ToolError("invalid_plan", "Фильтр по тарифу доступен для документов о тарифах.")
        if not isinstance(step, CalculateChange):
            continue
        measures = []
        for ref in (step.before, step.after):
            if not 1 <= ref.step < index:
                raise ToolError("invalid_plan", "Расчёт должен ссылаться на предыдущие шаги.")
            source = plan.steps[ref.step - 1]
            if isinstance(source, MetricQuery) and ref.field == "value":
                measures.append(source.metric)
            elif isinstance(source, TariffPrice) and (
                ref.field == "price" or (ref.field == "previous_price" and source.include_previous)
            ):
                measures.append("price")
            else:
                raise ToolError("invalid_plan", "У шага-источника нет указанного числового поля.")
        if measures[0] != measures[1]:
            raise ToolError("invalid_plan", "Для расчёта изменения нужны значения одного показателя.")


def rubles(value: float) -> str:
    return f"{value:,.2f}".rstrip("0").rstrip(".").replace(",", "\u00a0").replace(".", ",") + "\u00a0₽"


def read_price(execution: Execution, step: TariffPrice, snapshot: date) -> tuple[dict, str]:
    at = step.on_date or snapshot
    if at > snapshot:
        raise ToolError("outside_snapshot", "Сведений о цене после даты среза нет.")
    docs = execution.search("стоимость", kind="tariff", plan=step.plan, as_of=at.isoformat(), recent=True)
    if not docs or (docs[0]["metadata"].get("valid_to") and docs[0]["metadata"]["valid_to"] < at.isoformat()):
        raise ToolError("missing_data", "На указанную дату нет действующего документа о тарифе.")

    def price(doc) -> int:
        match = PRICE.search(doc["sections"].get("Стоимость", ""))
        if not match:
            raise ToolError("missing_data", "В документе не удалось подтвердить цену за лицензию в месяц.")
        return int("".join(match[1].split()))

    current = price(docs[0])
    values = {"price": current}
    text = f"Тариф {step.plan.title()} на {at:%d.%m.%Y} — {rubles(current)} за лицензию в месяц."
    cite(execution, docs[0], "Стоимость")
    if step.include_previous:
        if len(docs) >= 2:
            try:
                previous = price(docs[1])
            except ToolError:
                return values, text + " Цену в предыдущей версии подтвердить не удалось."
            values["previous_price"] = previous
            cite(execution, docs[1], "Стоимость")
            text += f" В предыдущей версии — {rubles(previous)} за лицензию в месяц."
        else:
            text += " Предыдущей версии в корпусе нет."
    return values, text


def run_step(execution: Execution, step: PlanStep, snapshot: date,
             outputs: dict[int, dict], plan: list[PlanStep]) -> tuple[dict, str]:
    if isinstance(step, TariffPrice):
        return read_price(execution, step, snapshot)
    if isinstance(step, DocumentSearch):
        docs = execution.search(step.query[:500], kind=step.kind, plan=step.plan, version=step.version,
                                as_of=snapshot.isoformat(), current=step.version is None)
        match = next((doc for doc in docs if not step.section or step.section in doc["sections"]), None)
        if match is None:
            raise ToolError("missing_data", "Подходящий документ или раздел не найден.")
        section = step.section or next(iter(match["sections"]))
        return {}, cite(execution, match, section)
    if isinstance(step, SupportSQL):
        result = execution.call(
            "sql", {"template": "text_to_sql", "sql": step.sql[:4000]},
            lambda: select_support(execution.corpus.db, step.sql), lambda value: value,
        )
        rows = result["rows"]
        if not rows:
            raise ToolError("missing_data", "По условиям запроса строки не найдены.")
        if all(value is None for row in rows for value in row.values()):
            raise ToolError("missing_data", "В данных запроса нет значений.")
        step_index = len(execution.steps) - 1
        lines = []
        for index, row in enumerate(rows):
            execution.fact(step_index, "sql", metric="text_to_sql", table_sources=result["sources"],
                           row_index=index, values=row)
            cells = [f"{column} — {value if value is not None else 'нет значения'}" for column, value in row.items()]
            lines.append(" · ".join(cells))
        return {"rows": rows}, "\n".join(lines)
    if isinstance(step, MetricQuery):
        if not DATA_START <= step.start <= step.end <= DATA_END:
            raise ToolError("outside_snapshot", "Период для запроса выходит за границы данных SQLite.")
        if step.metric == "revenue" and (
            step.start.day != 1 or step.end.day != monthrange(step.end.year, step.end.month)[1]
        ):
            raise ToolError("invalid_input", "Признанная выручка считается за полные месяцы.")
        period = f"{step.start.isoformat()} — {step.end.isoformat()}"
        rows = execution.sql(step.metric, period, [{**date_window(step.start, step.end), "plan": step.plan}])
        record_rows(execution, step.metric, period, rows)
        value = rows[0]["value"]
        label = METRIC_LABELS[step.metric]
        if step.plan:
            label += f" по тарифу {step.plan.title()}"
        formatted = rubles(value) if step.metric in {"revenue", "refund_amount"} else str(value)
        return {"value": value}, f"{label} за {period} — {formatted}."

    before = outputs.get(step.before.step, {}).get(step.before.field)
    after = outputs.get(step.after.step, {}).get(step.after.field)
    if before is None or after is None:
        raise ToolError("missing_data", "Для сравнения не хватает одного из исходных значений.")

    def change():
        delta = round(after - before, 2)
        return {"absolute": delta, "percent": round(100 * delta / before, 2) if before else None}

    result = execution.call("calculate", {**step.model_dump(), "values": {"before": before, "after": after}},
                            change, lambda values: values)
    percent = result["percent"]
    percent_text = "процент недоступен при нулевом исходном значении" if percent is None else (
        f"{percent:+g}".replace(".", ",") + "%"
    )
    source = plan[step.before.step - 1]
    label = "Цена за лицензию" if isinstance(source, TariffPrice) else METRIC_LABELS[source.metric]
    absolute = result["absolute"]
    if isinstance(source, TariffPrice) or source.metric in {"revenue", "refund_amount"}:
        formatted = ("+" if absolute > 0 else "") + rubles(absolute)
    else:
        formatted = f"{absolute:+g}"
    return result, f"{label}, изменение — {formatted} ({percent_text})."


@dataclass
class LLMPlanner:
    client: object
    prompt: str
    tracer: object | None = None

    def run(self, corpus: Corpus, session: Session, question: str, as_of: datetime) -> dict:
        started = perf_counter()
        tracing = self.tracer.start_as_current_observation(
            name="llm_planner_request", as_type="chain", input={"question": question},
            metadata={"dataset": "web_demo", "mode": "llm_planner"},
        ) if self.tracer is not None else nullcontext()
        with tracing as span:
            result = self._run(corpus, session, question, as_of)
            result["duration_ms"] = round((perf_counter() - started) * 1000, 3)
            if span is not None:
                result["trace_id"] = self.tracer.get_current_trace_id()
                span.update(output={"status": result["status"], "text": result["text"], "facts": result["facts"]},
                            metadata={"duration_ms": result["duration_ms"], "step_count": len(result["steps"]),
                                      "model_cost_usd": result["model_cost_usd"]})
        return result

    def _run(self, corpus: Corpus, session: Session, question: str, as_of: datetime) -> dict:
        metadata = {"steps": [], "facts": [], "model_calls": 0, "model_cost_usd": 0, "ttft_ms": None}
        if ACCESS_DENIED.search(question):
            return {**metadata, **response("refuse", "Доступно чтение учебных данных.", reason="access_denied")}
        session.expire(as_of)
        payload = {"question": question, "reference_date": as_of.date().isoformat(),
                   "sqlite_start": DATA_START.isoformat(), "sqlite_end": DATA_END.isoformat(),
                   "previous_questions": list(session.history)}
        session.turn(question, as_of)
        event = {"step": "plan_llm", "step_index": 0,
                 "input": {"model_requested": MODEL, "prompt_version": PROMPT_FILE.stem,
                           "prompt_sha256": sha256_text(self.prompt), **payload}}
        plan = structured_step(self.client, self.prompt, ToolPlan, payload, event,
                               tracer=self.tracer, max_output_tokens=MAX_OUTPUT_TOKENS)
        metadata.update(steps=[event], model_calls=1, model_cost_usd=event["model_cost_usd"], ttft_ms=event["ttft_ms"])
        if plan is None:
            return {**metadata, **response("report_model_error", "Модель не смогла составить план.",
                                           reason=event["error"]["code"])}
        try:
            validate_plan(plan)
        except ToolError as error:
            return {**metadata, **response("report_model_error", str(error), reason=error.code)}
        if plan.status == "clarify":
            return {**metadata, **response("clarify", (plan.clarification or "Уточните вопрос.")[:300],
                                           reason="missing_inputs")}
        if plan.status == "refuse":
            return {**metadata, **response("refuse", "Подключённых инструментов или данных для ответа недостаточно.",
                                           reason="unsupported")}
        execution = Execution(corpus, MAX_STEPS + 1, {}, tracer=self.tracer)
        execution.steps = metadata["steps"]
        metadata["facts"] = execution.facts
        outputs = {}
        lines = []
        failures = []
        missing_previous = False
        for index, step in enumerate(plan.steps, start=1):
            try:
                values, text = run_step(execution, step, as_of.date(), outputs, plan.steps)
                outputs[index] = values
                lines.append(f"{index}. {text}")
                if isinstance(step, TariffPrice) and step.include_previous and "previous_price" not in values:
                    missing_previous = True
            except ToolError as error:
                failures.append(error)
                lines.append(f"{index}. {error}")
        if not outputs:
            failure = failures[0]
            status = "refuse" if failure.code in {"missing_data", "outside_snapshot"} else "report_tool_error"
            return {**metadata, **response(status, "\n".join(lines), reason=failure.code)}
        if plan.status == "partial_answer":
            lines.append("Для остальных частей вопроса в подключённых источниках недостаточно данных.")
        partial = bool(failures) or missing_previous or plan.status == "partial_answer"
        reason = failures[0].code if failures else "missing_data" if partial else None
        return {**metadata, **response("partial_answer" if partial else "answer", "\n".join(lines),
                                       reason=reason, answer=outputs)}
