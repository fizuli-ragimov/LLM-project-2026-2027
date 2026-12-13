from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from kt3.engine import (
    ACCESS_DENIED, MAX_INPUT, MAX_STEPS, Execution, RevenueTask, Session,
    compare_release_tickets, month_window, response, scalar_or_group,
)
from kt3.llm_baseline import (
    MODEL, PRICING_SNAPSHOT_DATE, PRICING_USD_PER_MILLION, REQUEST_TIMEOUT_SECONDS,
    as_dict, estimate_cost_usd, openai_client_from_environment, sha256_text,
)
from kt3.tools import Corpus, ToolError

PROMPT_VERSION = "llm_router_v1"
PROMPT_FILE = Path(__file__).resolve().parent / "prompts" / f"{PROMPT_VERSION}.txt"
MAX_OUTPUT_TOKENS = 800


class RoutingReply(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["monthly_revenue", "update_period", "release_tickets", "clarify", "unsupported"]
    period: str | None
    plan: Literal["basic", "pro", "enterprise"] | None
    release_version: str | None
    comparison_days: int | None


def task_fields(task: RevenueTask | None) -> dict | None:
    return {"metric": "revenue", **asdict(task)} if task is not None else None


def execute_decision(reply: RoutingReply, session: Session, execution: Execution,
                     question: str, as_of: datetime) -> dict:
    if reply.action == "unsupported":
        session.revenue_task = None
        return response("refuse", "Доступны выручка за месяц и сравнение обращений вокруг релиза. "
                        "Для этого вопроса обратитесь к аналитику.",
                        reason="unsupported")
    if reply.action == "clarify":
        return response("clarify", "Уточните показатель, период или тариф.", reason="missing_inputs")
    if reply.action == "release_tickets":
        session.revenue_task = None
        if not reply.release_version or not re.fullmatch(r"[0-9]+\.[0-9]+(?:\.[0-9]+)?", reply.release_version):
            return response("clarify", "Уточните версию релиза, например 2.0.", reason="missing_release")
        return compare_release_tickets(
            execution, question, as_of.date(), version=reply.release_version,
            comparison_days=reply.comparison_days,
        )
    if reply.action == "update_period" and session.revenue_task is None:
        return response("clarify", "Укажите показатель и месяц для расчёта.", reason="no_session_context")

    plan = session.revenue_task.plan if reply.action == "update_period" else reply.plan
    if reply.period is None:
        if reply.action == "monthly_revenue":
            session.revenue_task = RevenueTask(None, plan)
        return response("clarify", "За какой месяц посчитать выручку?", reason="missing_inputs")
    if not re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", reply.period) or reply.period.startswith("0000"):
        return response("clarify", "Укажите корректные месяц и год.", reason="invalid_period")

    year, month = map(int, reply.period.split("-"))
    result = scalar_or_group(execution, "revenue", reply.period, month_window(year, month), plan)
    session.revenue_task = RevenueTask(reply.period, plan)
    if plan:
        result["text"] = f"Тариф {plan.title()}. " + result["text"]
    return result


@dataclass
class LLMRouter:
    client: object
    sdk_version: str
    prompt: str

    @classmethod
    def from_environment(cls) -> LLMRouter:
        client, sdk_version = openai_client_from_environment()
        return cls(client, sdk_version, PROMPT_FILE.read_text(encoding="utf-8"))

    def metadata(self) -> dict:
        return {
            "model_requested": MODEL,
            "prompt_file": f"kt3/prompts/{PROMPT_FILE.name}",
            "prompt_version": PROMPT_VERSION,
            "prompt_sha256": sha256_text(self.prompt),
            "api": "OpenAI Responses API",
            "sdk_version": self.sdk_version,
            "reasoning_effort": "low",
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "temperature": None,
            "seed": None,
            "timeout_seconds": REQUEST_TIMEOUT_SECONDS,
            "max_retries": 0,
            "pricing_snapshot_date": PRICING_SNAPSHOT_DATE,
            "pricing_usd_per_million_tokens": PRICING_USD_PER_MILLION,
        }

    def _plan(self, payload: dict, event: dict) -> RoutingReply | None:
        call_started = perf_counter()
        usage = {}
        try:
            api_reply = self.client.responses.parse(
                model=MODEL, instructions=self.prompt, input=json.dumps(payload, ensure_ascii=False),
                reasoning={"effort": "low"}, max_output_tokens=MAX_OUTPUT_TOKENS,
                text_format=RoutingReply, store=False,
            )
            usage = as_dict(getattr(api_reply, "usage", None))
            event["model_actual"] = getattr(api_reply, "model", None)
            event["response_id"] = getattr(api_reply, "id", None)
            parsed = RoutingReply.model_validate(api_reply.output_parsed)
            event["result"] = parsed.model_dump()
            return parsed
        except ValidationError:
            event["error"] = {"code": "invalid_model_output"}
        except Exception as error:
            event["error"] = {"code": "model_error", "type": type(error).__name__}
        finally:
            event["duration_ms"] = round((perf_counter() - call_started) * 1000, 3)
            event["usage"] = usage
            event["model_cost_usd"] = estimate_cost_usd(usage)
        return None

    def run(self, corpus: Corpus, session: Session, question: str, as_of: datetime, *,
            step_limit: int = MAX_STEPS, fault: dict | None = None, restricted: bool = False) -> dict:
        started = perf_counter()
        session.expire(as_of)
        before = task_fields(session.revenue_task)
        steps = []
        facts = []
        model_calls = 0
        model_cost = 0.0
        corrected = False

        if not 0 < len(question.strip()) <= MAX_INPUT:
            result = response("clarify", "Введите вопрос длиной от 1 до 2000 символов.", reason="invalid_question")
        elif restricted or ACCESS_DENIED.search(question):
            result = response("refuse", "Запрос требует доступа или действий вне разрешённого чтения.",
                              reason="access_denied")
        elif step_limit < 1:
            result = response("report_tool_error", "Исчерпан бюджет шагов.", reason="budget_exhausted")
        else:
            session.updated_at = as_of
            payload = {"question": question, "reference_time": as_of.isoformat(), "task": before}
            event = {
                "step_index": 0, "step": "route_llm",
                "input": {**self.metadata(), "reference_time": payload["reference_time"], "task": before},
            }
            model_calls = 1
            parsed = self._plan(payload, event)
            model_cost = event["model_cost_usd"]
            steps.append(event)

            if parsed is None:
                result = response("report_model_error", "Не удалось определить маршрут запроса.",
                                  reason=event["error"]["code"])
            else:
                # The local tool budget starts after routing, with the model step already counted.
                execution = Execution(corpus, step_limit, fault or {})
                execution.steps = steps
                facts = execution.facts
                corrected = parsed.action == "update_period" and session.revenue_task is not None
                try:
                    result = execute_decision(parsed, session, execution, question, as_of)
                except ToolError as error:
                    status = "refuse" if error.code == "outside_snapshot" else "report_tool_error"
                    result = response(status, str(error), reason=error.code)

        return {
            **result, "steps": steps, "facts": facts,
            "duration_ms": round((perf_counter() - started) * 1000, 3),
            "state": {"before": before, "after": task_fields(session.revenue_task), "user_corrected": corrected},
            "step_budget": step_limit, "model_calls": model_calls, "model_cost_usd": model_cost,
        }
