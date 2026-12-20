import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from llm_system.context import compact_catalog, compact_observations
from llm_system.database import AnalyticsDatabase
from llm_system.documents import DocumentStore
from llm_system.provider import OpenAIProvider
from llm_system.schemas import AgentStep, CompletionStep, Period
from llm_system.service import AnalyticsService
from test_llm_system import CASES, answer_step, citation, claim, measure, search_step, sql_step, unpack_input


def completion_step(template, citations=(), claims=(), complete=True):
    return CompletionStep(action="answer", answer=answer_step(template, citations, complete, claims).answer)


class OptimizationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = AnalyticsDatabase()
        cls.addClassCleanup(cls.db.close)
        cls.documents = DocumentStore()

    def setUp(self):
        self.api = Mock()
        self.service = AnalyticsService(self.db, OpenAIProvider(self.api), self.documents)

    def sequence(self, *outputs):
        self.api.responses.parse.side_effect = [
            output if isinstance(output, Exception) else SimpleNamespace(output_parsed=output, model="gpt-6.2-sol", usage={"input_tokens": 10, "output_tokens": 20})
            for output in outputs
        ]

    def call(self, index):
        return self.api.responses.parse.call_args_list[index].kwargs

    def run_case(self, case_id):
        return self.service.run(CASES[case_id]["question"], CASES[case_id]["reference_time"])

    def test_catalog_roundtrip_including_historical_filter(self):
        for as_of in ("2024-01-01", "2026-01-01", "2026-10-01"):
            entries = self.documents.catalog(as_of)
            packed = compact_catalog(entries)
            unpacked = [{key: value for key, value in zip(packed["columns"], row) if value is not None}
                        for row in packed["rows"]]
            self.assertEqual(entries, unpacked)

    def test_observation_rows_preserve_column_order_and_original(self):
        data = [{"id": "s0", "kind": "sql", "periods": [],
                 "request": {"query": "SELECT 1", "parameters": [], "periods": [], "measures": []},
                 "result": {"columns": ["b", "a"], "rows": [{"a": 0, "b": None}, {"a": 9, "b": "текст"}],
                            "row_count": 2, "sources": []}}]
        saved = json.loads(json.dumps(data))
        packed = compact_observations(data)[0]
        self.assertEqual(packed["result"]["rows"], [[None, 0], ["текст", 9]])
        self.assertEqual(packed["result"]["columns"], ["b", "a"])
        self.assertEqual(data, saved)
        self.assertNotIn("periods", packed["request"])

    def test_sql_finalization_uses_small_context_and_full_evidence(self):
        self.sequence(sql_step("SELECT COUNT(*) AS n FROM customers", finish=True),
                      completion_step("{s0r0c0} компаний.", claims=[claim("s0r0c0")]))
        result = self.run_case("eval_021")
        self.assertEqual(result["status"], "answer")
        self.assertEqual(result["facts"][0]["value"], 3000)
        self.assertEqual(result["data"][0]["result"]["rows"], [{"n": 3000}])
        self.assertEqual(self.api.responses.parse.call_count, 2)
        planner, finalizer = self.call(0), self.call(1)
        self.assertIs(planner["text_format"], AgentStep)
        self.assertIs(finalizer["text_format"], CompletionStep)
        self.assertIn("schema", unpack_input(planner["input"]))
        final_payload = unpack_input(finalizer["input"])
        self.assertNotIn("schema", final_payload)
        self.assertNotIn("document_catalog", final_payload)
        self.assertIn("semantic_layer", final_payload)
        self.assertEqual(final_payload["observations"][0]["result"]["rows"], [[3000]])
        self.assertEqual(result["steps"][2]["phase"], "finalize")
        self.assertEqual(result["usage"]["model_calls"], 2)

    def test_document_finalization_checks_quotes(self):
        self.sequence(search_step(doc_ids=["policy_refund_v2"], finish=True),
                      completion_step("Возврат можно запросить в течение 7 календарных дней.",
                                      [citation("s0d0q0", "7 календарных дней после первого платежа по новой подписке")]))
        result = self.run_case("eval_038")
        self.assertEqual(result["status"], "answer")
        self.assertIn("refund_v2.md", result["sources"][0])
        self.assertEqual(result["facts"][0]["section"], "Срок подачи запроса")
        self.assertEqual(self.api.responses.parse.call_count, 2)

    def test_mixed_case_finishes_after_second_tool_and_static_context_repeats(self):
        self.sequence(search_step(doc_ids=["release_2_0"]),
                      sql_step("SELECT SUM(CASE WHEN substr(created_at,1,10) BETWEEN ? AND ? THEN 1 ELSE 0 END) AS before, SUM(CASE WHEN substr(created_at,1,10) BETWEEN ? AND ? THEN 1 ELSE 0 END) AS after FROM support_tickets",
                               ["2026-01-17", "2026-02-14", "2026-02-15", "2026-03-15"],
                               [Period(start="2026-01-17", end="2026-02-14"), Period(start="2026-02-15", end="2026-03-15")],
                               [measure("before", periods=[0]), measure("after", periods=[1])], finish=True),
                      completion_step("Дата релиза {s0d0_published_at}: до — {s1r0c0}, после — {s1r0c1} обращений.",
                                      [citation("s0d0_published_at", "2026-02-15")],
                                      [claim("s1r0c0", periods=["s1p0"]), claim("s1r0c1", periods=["s1p1"])]))
        result = self.run_case("eval_043")
        self.assertEqual(result["status"], "answer")
        self.assertEqual(result["data"][1]["result"]["rows"], [{"before": 206, "after": 891}])
        self.assertEqual(self.call(0)["input"][0], self.call(1)["input"][0])
        self.assertEqual(self.call(0)["instructions"], self.call(1)["instructions"])
        self.assertNotEqual(self.call(0)["input"][1], self.call(1)["input"][1])
        self.assertEqual(len(unpack_input(self.call(2)["input"])["observations"]), 2)
        self.assertIs(self.call(2)["text_format"], CompletionStep)

    def test_finalization_can_return_to_planning_once(self):
        self.sequence(search_step(doc_ids=["release_2_0"], finish=True),
                      CompletionStep(action="continue", answer=None),
                      sql_step("SELECT COUNT(*) AS n FROM support_tickets", finish=True),
                      answer_step("{s1r0c0} обращений.", claims=[claim("s1r0c0")]))
        result = self.run_case("eval_043")
        self.assertEqual(result["status"], "answer")
        self.assertEqual(self.call(2)["text_format"], AgentStep)
        self.assertEqual(self.call(3)["text_format"], AgentStep)
        self.assertEqual(unpack_input(self.call(2)["input"])["remaining_tool_calls"], 5)
        self.assertEqual(result["usage"]["model_calls"], 4)

    def test_partial_or_malformed_finalization_returns_to_planner(self):
        for rejected in (completion_step("Недостаточно данных.", complete=False), {"action": "answer", "answer": None}):
            with self.subTest(rejected=rejected):
                self.api.reset_mock()
                self.sequence(sql_step("SELECT COUNT(*) AS n FROM customers", finish=True),
                              rejected, answer_step("{s0r0c0} компаний.", claims=[claim("s0r0c0")]))
                result = self.run_case("eval_021")
                self.assertEqual(result["status"], "answer")
                self.assertIs(self.call(2)["text_format"], AgentStep)
                self.assertEqual(result["usage"]["model_calls"], 3)

    def test_finalization_uses_same_answer_repair(self):
        self.sequence(sql_step("SELECT COUNT(*) AS n FROM customers", finish=True),
                      completion_step("99999 компаний."),
                      answer_step("{s0r0c0} компаний.", claims=[claim("s0r0c0")]).answer)
        result = self.run_case("eval_021")
        self.assertEqual(result["status"], "answer")
        self.assertNotIn("99999", result["text"])
        self.assertEqual(result["steps"][4]["step"], "answer_repair")
        self.assertEqual(unpack_input(self.call(2)["input"])["observations"][0]["result"]["rows"], [[3000]])

    def test_empty_tool_skips_finalization_and_errors_are_not_duplicated(self):
        self.sequence(search_step(doc_ids=["unknown"], finish=True),
                      search_step(doc_ids=["policy_refund_v2"], finish=True),
                      completion_step("В течение 7 календарных дней.", [citation("s1d0q0", "7 календарных дней после первого платежа по новой подписке")]))
        result = self.run_case("eval_038")
        self.assertEqual(result["status"], "answer")
        retry = unpack_input(self.call(1)["input"])
        self.assertIs(self.call(1)["text_format"], AgentStep)
        self.assertEqual(retry["previous_error"]["error"], "no_documents")
        self.assertEqual(retry["tool_errors"], [])
        self.assertEqual(unpack_input(self.call(2)["input"])["tool_errors"][0]["error"], "no_documents")

    def test_finalization_timeout_preserves_data_without_extra_paid_retry(self):
        self.sequence(sql_step("SELECT COUNT(*) AS n FROM customers", finish=True), TimeoutError())
        result = self.run_case("eval_021")
        self.assertEqual(result["reason"], "model_timeout")
        self.assertEqual(result["status"], "partial_answer")
        self.assertEqual(result["data"][0]["result"]["rows"], [{"n": 3000}])
        self.assertEqual(self.api.responses.parse.call_count, 2)

    def test_tool_budget_remains_six_with_one_fallback(self):
        self.sequence(sql_step("SELECT COUNT(*) AS n FROM customers", finish=True),
                      CompletionStep(action="continue", answer=None),
                      *[sql_step("SELECT COUNT(*) AS n FROM customers", finish=True)] * 6)
        result = self.run_case("eval_021")
        self.assertEqual(result["reason"], "budget_exhausted")
        self.assertEqual(len(result["data"]), 6)
        self.assertEqual(self.api.responses.parse.call_count, 8)
        self.assertEqual(unpack_input(self.call(7)["input"])["remaining_tool_calls"], 0)


if __name__ == "__main__":
    unittest.main()
