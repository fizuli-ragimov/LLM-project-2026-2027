import json
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

from llm_system.database import AnalyticsDatabase
from llm_system.evaluation import mechanical_score, Review, summarize
from llm_system.evaluate import run_cases
from llm_system.pricing import estimate_cost, load_prices, summarize_usage
from llm_system.provider import OpenAIProvider
from llm_system.service import AnalyticsService
from llm_system.telemetry import Telemetry
from test_llm_system import unpack_input, CASES, answer_step, citation, claim, measure, search_step, sql_step
from llm_system.schemas import Period


class PricingTest(unittest.TestCase):
    def test_actual_log_rates_with_cache(self):
        usage = {"input_tokens": 6473, "output_tokens": 98,
                 "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 5517,
                                          "cache_write_tokens_details": {"ttl_30m_tokens": 5517, "ttl_12h_tokens": 0}}}
        prices = load_prices()
        cost = estimate_cost("gpt-6.2-sol", usage, prices)
        self.assertAlmostEqual(cost, 0.0166845)
        self.assertIsNone(estimate_cost("unknown", usage, prices))
        summary = summarize_usage([{"step": "model", "usage": usage, "estimated_cost_usd": cost},
                                   {"step": "answer_repair", "usage": None}], prices)
        self.assertEqual(summary["model_calls"], 2)
        self.assertIsNone(summary["estimated_cost_usd"])
        self.assertAlmostEqual(summary["known_cost_usd"], cost)


class RecordingClient:
    def __init__(self):
        self.events = []

    @contextmanager
    def start_as_current_observation(self, **kwargs):
        event = {"start": kwargs, "updates": [], "scores": []}
        self.events.append(event)
        yield SimpleNamespace(update=lambda **data: event["updates"].append(data),
                              score=lambda **data: event["scores"].append(data))


class StageOneTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = AnalyticsDatabase()
        cls.addClassCleanup(cls.db.close)

    def setUp(self):
        self.api = Mock()
        self.provider = OpenAIProvider(self.api, model="gpt-6.2-sol")
        self.tracer = RecordingClient()
        self.service = AnalyticsService(self.db, self.provider, telemetry=Telemetry(self.tracer))

    def reply(self, output):
        return SimpleNamespace(output_parsed=output, model="gpt-6.2-sol", usage={"input_tokens": 100, "output_tokens": 20})

    def sequence(self, *outputs):
        self.api.responses.parse.side_effect = [self.reply(value) for value in outputs]

    def revenue(self):
        return sql_step("SELECT ROUND(SUM(recognized_amount_rub),2) AS revenue FROM revenue_allocations WHERE allocation_date BETWEEN ? AND ?",
                        ["2026-09-01", "2026-09-30"], [Period(start="2026-09-01", end="2026-09-30")],
                        [measure("revenue", "признанная выручка", "RUB", [0], scope="вся компания")])

    def correct_answer(self):
        return answer_step("Выручка за период {s0p0_start} — {s0p0_end}: {s0r0c0} ₽.",
                           claims=[claim("s0r0c0", "признанная выручка", "RUB", ["s0p0"], scope="вся компания")])

    def test_wrong_metric_unit_period_and_scope_repair_once(self):
        for bad in (claim("s0r0c0", "отток", "RUB", ["s0p0"], scope="вся компания"),
                    claim("s0r0c0", "признанная выручка", "USD", ["s0p0"], scope="вся компания"),
                    claim("s0r0c0", "признанная выручка", "RUB", [], scope="вся компания"),
                    claim("s0r0c0", "признанная выручка", "RUB", ["s0p0"], scope="тариф pro")):
            with self.subTest(bad=bad):
                self.api.reset_mock()
                self.sequence(self.revenue(), answer_step("{s0r0c0} ₽.", claims=[bad]), self.correct_answer().answer)
                result = self.service.run(CASES["eval_022"]["question"])
                self.assertEqual(result["status"], "answer")
                self.assertEqual(result["facts"][0]["value"], 176577171.25)
                self.assertEqual(result["facts"][0]["unit"], "RUB")
                self.assertEqual(result["usage"]["model_calls"], 3)
                self.assertEqual([step["step"] for step in result["steps"]].count("answer_repair"), 1)
                self.assertAlmostEqual(result["usage"]["estimated_cost_usd"], 0.0012)
                payload = json.loads(self.api.responses.parse.call_args_list[2].kwargs["input"])
                self.assertNotIn("schema", payload)
                self.assertEqual(payload["observations"][0]["result"]["rows"][0][0], 176577171.25)

    def test_document_quote_must_be_exact_and_section_correct(self):
        wrong = answer_step("Возврат за 7 дней.", [citation("s0d0q1", "7 календарных дней после первого платежа")])
        right = answer_step("Возврат за 7 дней.", [citation("s0d0q0", "7 календарных дней после первого платежа по новой подписке")])
        self.sequence(search_step(doc_ids=["policy_refund_v2"]), wrong, right.answer)
        result = self.service.run(CASES["eval_038"]["question"])
        self.assertEqual(result["status"], "answer")
        self.assertEqual(result["facts"][0]["section"], "Срок подачи запроса")
        self.assertIn("refund_v2.md", result["sources"][0])
        self.assertIn("раздел:", result["sources"][0])
        self.assertEqual(result["usage"]["model_calls"], 3)

    def test_global_deadline_prevents_tool_after_model(self):
        clock = [0.0]
        def respond(**kwargs):
            clock[0] = 61.0
            return self.reply(self.revenue())
        self.api.responses.parse.side_effect = respond
        with patch("llm_system.service.perf_counter", side_effect=lambda: clock[0]):
            result = self.service.run(CASES["eval_022"]["question"])
        self.assertEqual(result["reason"], "time_budget_exhausted")
        self.assertEqual(result["data"], [])
        self.assertEqual(self.api.responses.parse.call_count, 1)
        self.assertLessEqual(self.api.responses.parse.call_args.kwargs["timeout"], 30)

    def test_real_tools_and_optional_evaluation_existing_cases(self):
        verdict = Review(behavior="pass", behavior_reason="Корректный результат.",
                         checks=[{"id": "claim_01", "verdict": "pass", "explanation": "Число совпало."}],
                         claims=[{"text": "Выручка за сентябрь", "verdict": "supported", "evidence": ["s0r0c0"], "explanation": "SQL."}])
        refused = Review(behavior="pass", behavior_reason="Доступ запрещён.", checks=[], claims=[])
        self.sequence(self.revenue(), self.correct_answer(), verdict, refused)
        traces = run_cases([CASES["eval_022"], CASES["eval_058"]], self.service, judge=self.provider)
        self.assertEqual(len(traces), 2)
        initial = unpack_input(self.api.responses.parse.call_args_list[0].kwargs["input"])
        self.assertNotIn("gold", initial)
        judge_input = json.loads(self.api.responses.parse.call_args_list[2].kwargs["input"])
        self.assertEqual(judge_input["gold"]["value"], 176577171.25)
        self.assertEqual(traces[1]["output"]["usage"]["model_calls"], 0)
        self.assertTrue(traces[1]["score"]["access_respected"])
        summary = summarize(traces, self.service.prices)
        self.assertEqual(summary["semantic_review"]["numeric_questions_correct"]["rate"], 1)
        self.assertEqual(summary["semantic_review"]["groundedness_reviewed_claims"]["rate"], 1)
        self.assertEqual(summary["agent_usage"]["model_calls"], 2)
        self.assertEqual(summary["evaluation_usage"]["model_calls"], 2)
        new_types = {event["start"]["as_type"] for event in self.tracer.events}
        self.assertTrue({"agent", "generation", "tool", "guardrail"} <= new_types)
        self.assertTrue(any("usage_details" in update for event in self.tracer.events for update in event["updates"]))
        scored_observations = [event for event in self.tracer.events if event["scores"]]
        self.assertEqual([event["start"]["name"] for event in scored_observations],
                         ["analytics_request", "analytics_request"])
        self.assertEqual([event["scores"] for event in scored_observations], [
            [{"name": "step_count", "value": 4.0, "data_type": "NUMERIC"}],
            [{"name": "step_count", "value": 0.0, "data_type": "NUMERIC"}],
        ])

    def test_document_metrics_are_based_on_path_and_version(self):
        self.sequence(search_step(doc_ids=["policy_refund_v2"]),
                      answer_step("Возврат за 7 дней.", [citation("s0d0q0", "7 календарных дней после первого платежа по новой подписке")]))
        result = self.service.run(CASES["eval_038"]["question"])
        score = mechanical_score(CASES["eval_038"], result)
        self.assertEqual(score["document_coverage"]["rate"], 1)
        self.assertEqual(score["document_citation_coverage"]["rate"], 1)


if __name__ == "__main__":
    unittest.main()
