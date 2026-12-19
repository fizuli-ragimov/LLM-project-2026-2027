import json
import os
import unittest
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from fastapi.testclient import TestClient

from kt3.llm_planner import ToolPlan
from kt3.llm_router import LLMRouter
from web.app import app


QUESTION = "На сколько процентов подорожал Pro и как изменилась выручка с марта по апрель 2026 года?"
PRICE = {"tool": "tariff_price", "plan": "pro", "on_date": None, "include_previous": True}
MARCH = {"tool": "query_metric", "metric": "revenue", "plan": "pro", "start": "2026-03-01", "end": "2026-03-31"}
APRIL = {**MARCH, "start": "2026-04-01", "end": "2026-04-30"}
SUPPORT_RANKING = """
    SELECT region, SUM(ticket_count) AS tickets FROM support_daily
    WHERE category = 'technical' AND day BETWEEN '2026-07-01' AND '2026-09-30'
    GROUP BY region ORDER BY tickets DESC, region LIMIT 3
"""


def change(before_step, before_field, after_step, after_field):
    return {
        "tool": "calculate_change",
        "before": {"step": before_step, "field": before_field},
        "after": {"step": after_step, "field": after_field},
    }


class PlannerTest(unittest.TestCase):
    def setUp(self):
        self.api = Mock()
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, {"OPENAI_API_KEY": "test-key", "KT4_WEB_TRACE": "0"}))
        router = LLMRouter(self.api, "fake", "")
        stack.enter_context(patch.object(LLMRouter, "from_environment", return_value=router))
        self.web = stack.enter_context(TestClient(app))

    def ask(self, plan, question=QUESTION, *, status="answer"):
        parsed = ToolPlan.model_validate({"status": status, "steps": plan, "clarification": None})
        stream = MagicMock()
        stream.get_final_response.return_value = SimpleNamespace(
            output_parsed=parsed, usage={"input_tokens": 100, "output_tokens": 50}, model="test-model",
        )
        self.api.responses.stream.return_value = nullcontext(stream)
        response = self.web.post("/api/ask", json={"question": question, "mode": "llm_planner"})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_composes_document_sql_and_calculations(self):
        result = self.ask([
            PRICE, MARCH, APRIL,
            change(1, "previous_price", 1, "price"),
            change(2, "value", 3, "value"),
        ])
        self.assertEqual(result["status"], "answer")
        self.assertEqual([step["step"] for step in result["steps"]],
                         ["plan_llm", "retrieve_documents", "sql", "sql", "calculate", "calculate"])
        self.assertEqual(result["answer"]["1"], {"price": 900, "previous_price": 800})
        self.assertEqual(result["answer"]["4"], {"absolute": 100, "percent": 12.5})
        self.assertEqual({fact["doc_id"] for fact in result["facts"] if fact["kind"] == "document"},
                         {"tariff_pro_v2", "tariff_pro_v3"})
        before, after = (result["answer"][str(index)]["value"] for index in (2, 3))
        self.assertEqual(result["answer"]["5"]["percent"], round(100 * (after - before) / before, 2))
        model_input = json.loads(self.api.responses.stream.call_args.kwargs["input"])
        self.assertEqual(model_input["question"], QUESTION)

    def test_price_only_follows_plan_without_sql(self):
        result = self.ask([PRICE, change(1, "previous_price", 1, "price")], "На сколько подорожал Pro?")
        self.assertEqual(result["status"], "answer")
        self.assertEqual([step["step"] for step in result["steps"]], ["plan_llm", "retrieve_documents", "calculate"])

    def test_missing_data_does_not_discard_successful_tool_output(self):
        future_price = {**PRICE, "on_date": "2027-01-01", "include_previous": False}
        result = self.ask([PRICE, future_price], "Сколько Pro стоит сейчас и сколько будет стоить в январе 2027?")
        self.assertEqual(result["status"], "partial_answer")
        self.assertEqual(result["reason"], "outside_snapshot")
        self.assertEqual(result["answer"]["1"]["price"], 900)
        self.assertNotIn("2", result["answer"])

    def test_forward_reference_rejected_before_tools(self):
        result = self.ask([MARCH, change(1, "value", 3, "value"), APRIL])
        self.assertEqual(result["reason"], "invalid_plan")
        self.assertEqual([step["step"] for step in result["steps"]], ["plan_llm"])

    def test_text_to_sql_returns_new_breakdown_and_cites_original_tables(self):
        question = "В каких трёх регионах было больше всего технических обращений в третьем квартале 2026 года?"
        result = self.ask([{"tool": "text_to_sql", "sql": SUPPORT_RANKING}], question)
        self.assertEqual(result["status"], "answer")
        self.assertEqual([step["step"] for step in result["steps"]], ["plan_llm", "sql"])
        self.assertEqual(result["steps"][1]["input"]["sql"], SUPPORT_RANKING)
        self.assertEqual(result["answer"]["1"]["rows"], [
            {"region": "moscow", "tickets": 134},
            {"region": "volga", "tickets": 105},
            {"region": "central", "tickets": 102},
        ])
        self.assertEqual(result["facts"][0]["table_sources"], ["support_tickets", "customers"])

    def test_generated_sql_has_read_and_result_limits(self):
        cases = {
            "UPDATE support_daily SET ticket_count = 0": "sql_rejected",
            "SELECT region FROM customers": "sql_rejected",
            "SELECT name FROM sqlite_master": "sql_rejected",
            "SELECT region FROM support_daily; SELECT 1": "sql_rejected",
            "SELECT region FROM support_daily": "row_limit",
        }
        for sql, reason in cases.items():
            with self.subTest(sql=sql):
                result = self.ask([{"tool": "text_to_sql", "sql": sql}])
                self.assertEqual(result["reason"], reason)
                self.assertEqual(result["facts"], [])
        self.assertEqual(self.ask([MARCH])["answer"]["1"]["value"], 22056360)


class PlannerAvailabilityTest(unittest.TestCase):
    def test_without_key_planner_is_unavailable(self):
        env = {"OPENAI_API_KEY": "", "KT4_WEB_TRACE": "0"}
        with patch.dict(os.environ, env), TestClient(app) as web:
            self.assertFalse(web.get("/api/config").json()["llm_available"])
            response = web.post("/api/ask", json={"question": QUESTION, "mode": "llm_planner"})
            self.assertEqual(response.status_code, 503)
