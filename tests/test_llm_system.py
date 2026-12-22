import calendar
import json
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from llm_system.database import AnalyticsDatabase, QueryRejected
from llm_system.provider import OpenAIProvider
from llm_system.documents import DocumentStore
from llm_system.memory import Conversation
from llm_system.schemas import AgentStep, AnswerReply, DocumentSearch, Period, SQLRequest, Measure, NumericClaim, DocumentCitation
from llm_system.service import AnalyticsService
from llm_system.evidence import render_answer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))


class DatabaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from build_eval import GroundTruth
        cls.truth = GroundTruth()
        cls.db = AnalyticsDatabase()
        cls.addClassCleanup(cls.db.close)

    def test_dynamic_segment_query_against_independent_ground_truth(self):
        result = self.db.query(
            """SELECT ROUND(SUM(recognized_amount_rub), 2) AS revenue_rub
               FROM revenue_allocations WHERE allocation_date BETWEEN ? AND ? AND segment=?""",
            ["2026-09-01", "2026-09-30", "small_business"],
        )
        expected = float(round(self.truth.revenue(date(2026, 9, 1), date(2026, 9, 30), segment="small_business"), 2))
        self.assertAlmostEqual(result["rows"][0]["revenue_rub"], expected, places=2)
        self.assertEqual(set(result["sources"]), {"revenue_allocations", "payments", "subscriptions", "customers"})

    def test_all_months_by_plan_against_independent_ground_truth(self):
        result = self.db.query(
            """SELECT substr(allocation_date, 1, 7) AS month, plan,
                      ROUND(SUM(recognized_amount_rub), 2) AS revenue_rub
               FROM revenue_allocations GROUP BY month, plan ORDER BY month, plan"""
        )
        self.assertEqual(result["row_count"], 72)
        for row in result["rows"]:
            start = date.fromisoformat(row["month"] + "-01")
            end = start.replace(day=calendar.monthrange(start.year, start.month)[1])
            expected = float(round(self.truth.revenue(start, end, plan=row["plan"]), 2))
            self.assertAlmostEqual(row["revenue_rub"], expected, places=2)

    def test_first_payments_and_arbitrary_grouping(self):
        result = self.db.query(
            """SELECT c.region, COUNT(*) AS n FROM first_successful_payments f
               JOIN customers c USING(customer_id) WHERE f.first_paid_at BETWEEN ? AND ?
               GROUP BY c.region ORDER BY n DESC""", ["2026-09-01", "2026-09-30"],
        )
        self.assertEqual(sum(row["n"] for row in result["rows"]),
                         self.truth.new_paying_count(date(2026, 9, 1), date(2026, 9, 30)))

    def test_repeated_queries_record_sources(self):
        for _ in range(2):
            self.assertEqual(self.db.query("SELECT COUNT(*) AS n FROM customers")["sources"], ["customers"])

    def test_deny_unsafe_statements_without_repair(self):
        for sql in [
            "DELETE FROM customers",
            "WITH x AS (SELECT 1) DELETE FROM customers",
            "SELECT count(*) FROM customers; DROP TABLE customers",
            "SELECT name FROM sqlite_master",
            "SELECT name FROM pragma_table_info('customers')",
            "SELECT load_extension('example') FROM customers",
            "PRAGMA query_only=OFF",
            "ATTACH DATABASE ':memory:' AS other",
        ]:
            with self.subTest(sql=sql), self.assertRaises(QueryRejected) as caught:
                self.db.query(sql)
            self.assertFalse(caught.exception.repairable)
        self.assertEqual(self.db.query("SELECT COUNT(*) AS n FROM customers")["rows"], [{"n": 3000}])

    def test_parameter_binding_and_validation(self):
        payload = "pro' OR 1=1; DELETE FROM customers; --"
        self.assertEqual(
            self.db.query("SELECT COUNT(*) AS n FROM subscriptions WHERE plan=?", [payload])["rows"],
            [{"n": 0}],
        )
        for params in (None, [True], [float("inf")], [float("nan")], [2**63]):
            with self.subTest(params=params), self.assertRaises(QueryRejected):
                self.db.query("SELECT COUNT(*) AS n FROM subscriptions WHERE plan=?", params)

    def test_limits(self):
        for sql in ("SELECT customer_id FROM customers", "SELECT customer_id AS A, region AS a FROM customers LIMIT 1"):
            with self.subTest(sql=sql), self.assertRaises(QueryRejected):
                self.db.query(sql)
        with patch("llm_system.database.SQL_TIMEOUT_SECONDS", 0):
            with self.assertRaises(QueryRejected) as caught:
                self.db.query("SELECT COUNT(*) AS n FROM customers a CROSS JOIN customers b")
        self.assertEqual(caught.exception.code, "timeout")
        self.assertEqual(self.db.query("SELECT COUNT(*) AS n FROM customers")["rows"], [{"n": 3000}])

    def test_repairable_errors(self):
        for sql in ("SELECT non_existing_column FROM customers", "SELECT 42 AS value"):
            with self.subTest(sql=sql), self.assertRaises(QueryRejected) as caught:
                self.db.query(sql)
            self.assertTrue(caught.exception.repairable)


CASES = {
    case["id"]: case
    for case in map(json.loads, (ROOT / "eval/visible.jsonl").read_text(encoding="utf-8").splitlines())
}
SCENARIOS = {
    case["id"]: case
    for case in json.loads((ROOT / "tests/fixtures/conversation_scenarios.json").read_text(encoding="utf-8"))
}


def unpack_input(model_input):
    if isinstance(model_input, str):
        return json.loads(model_input)
    result = {}
    for message in model_input:
        result.update(json.loads(message["content"]))
    return result


def search_request(**kwargs):
    return DocumentSearch(**({"query": "", "doc_ids": [], "kind": None, "plan": None,
                              "effective_on": None, "published_between": None,
                              "order": "relevance", "limit": 5} | kwargs))


def measure(column, metric="показатель", unit="единиц", periods=(), dimensions=(), scope="все данные"):
    return Measure(column=column, metric=metric, unit=unit, period_indices=list(periods), dimensions=list(dimensions), scope=scope)


def claim(cell, metric="показатель", unit="единиц", periods=(), dimensions=(), scope="все данные"):
    return NumericClaim(cell=cell, metric=metric, unit=unit, period_refs=list(periods), dimension_refs=list(dimensions), scope=scope)


def citation(ref, quote):
    return DocumentCitation(ref=ref, quote=quote)


def sql_step(query, parameters=(), periods=(), measures=None, *, finish=False):
    if measures is None:
        measures = [measure("n")] if " AS n" in query else []
    return AgentStep(action="sql", sql=SQLRequest(query=query, parameters=list(parameters), periods=list(periods), measures=measures),
                     search=None, answer=None, message="Вычислить показатель.", finish_after_tool=finish)


def search_step(*, finish=False, **kwargs):
    return AgentStep(action="search", sql=None, search=search_request(**kwargs), answer=None,
                     message="Найти документы.", finish_after_tool=finish)


def answer_step(template, citations=(), complete=True, claims=()):
    return AgentStep(action="answer", sql=None, search=None,
                     answer=AnswerReply(template=template, numeric_claims=list(claims), document_citations=list(citations), complete=complete),
                     message="Сформировать ответ.", finish_after_tool=False)


def terminal_step(action="clarify", message="Уточните запрос."):
    return AgentStep(action=action, sql=None, search=None, answer=None, message=message, finish_after_tool=False)


class DocumentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = DocumentStore()

    def ids(self, **kwargs):
        return [doc["metadata"]["doc_id"] for doc in self.store.search(search_request(**kwargs), "2026-10-01")]

    def test_catalog_and_refund_search(self):
        self.assertEqual(len(self.store.catalog("2026-10-01")), 24)
        self.assertEqual(self.ids(query="возврат", kind="policy", effective_on="2026-10-01"), ["policy_refund_v2"])
        self.assertEqual(self.ids(query="возврат", kind="policy", effective_on="2025-12-01"), ["policy_refund_v1"])
        self.assertEqual(self.ids(doc_ids=["unknown"]), [])

    def test_latest_releases_and_date_filters(self):
        expected = CASES["eval_012"]["expected_steps"][1]["expected_result"]["doc_ids"]
        self.assertEqual(self.ids(kind="release_note", order="newest", limit=3), list(reversed(expected)))
        result = self.ids(kind="release_note", published_between=Period(start="2026-02-01", end="2026-02-28"))
        self.assertEqual(result, ["release_2_0"])
        self.assertNotIn("release_2_1", [d["doc_id"] for d in self.store.catalog("2026-01-01")])

    def test_historical_tariff_versions(self):
        self.assertEqual(self.ids(kind="tariff", plan="pro", effective_on="2026-03-31"), ["tariff_pro_v2"])
        self.assertEqual(self.ids(kind="tariff", plan="pro", effective_on="2026-04-01"), ["tariff_pro_v3"])


class AnswerTest(unittest.TestCase):
    def setUp(self):
        self.observations = [{"id": "s0", "kind": "sql", "periods": [{"start": "2026-09-01", "end": "2026-09-30"}],
                              "result": {"columns": ["revenue_rub", "plan"], "rows": [{"revenue_rub": 26985205.0, "plan": "pro"}],
                                         "sources": ["payments"]}, "request": {"measures": [measure("revenue_rub", "выручка", "RUB", [0], ["plan"]).model_dump()]}}]

    def test_server_substitutes_exact_values_and_periods(self):
        text, refs, facts = render_answer(answer_step("С {s0p0_start} по {s0p0_end}: {s0r0c0} ₽, тариф {s0r0c1}.", claims=[claim("s0r0c0", "выручка", "RUB", ["s0p0"], ["s0r0c1"])]).answer,
                                   self.observations)
        self.assertIn("С 2026-09-01 по 2026-09-30: 26985205.0 ₽, тариф pro.", text)
        self.assertEqual(refs, ["payments"])

    def test_reject_unreferenced_numbers_invalid_indices_and_format_operations(self):
        for template in ("100000 ₽", "{s0r1c0}", "{s0r0c2}", "{s0p0_start} без значения", "{s0r0c0:.1f}",
                         "{s0r0c0.__class__}", "{s0r0c0!r}", "{s0r0c0} и ещё 42 ₽", "{"):
            with self.subTest(template=template), self.assertRaises(ValueError):
                render_answer(answer_step(template).answer, self.observations)
        with self.assertRaises(ValueError):
            render_answer(answer_step("Текст", [citation("s1d0q0", "нет")]).answer, self.observations)


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = AnalyticsDatabase()
        cls.addClassCleanup(cls.db.close)
        cls.documents = DocumentStore()

    def setUp(self):
        self.api = Mock()
        self.service = AnalyticsService(self.db, OpenAIProvider(self.api, model="test-model"), self.documents)

    def reply(self, output):
        return SimpleNamespace(output_parsed=output, model="test-model", usage={"input_tokens": 10, "output_tokens": 20})

    def sequence(self, *outputs):
        self.api.responses.parse.side_effect = [self.reply(value) if not isinstance(value, Exception) else value for value in outputs]

    def payload(self, index):
        return unpack_input(self.api.responses.parse.call_args_list[index].kwargs["input"])

    def run_case(self, case_id, **kwargs):
        case = CASES[case_id]
        return self.service.run(case["question"], case["reference_time"], **kwargs)

    def test_sql_and_answer_payload(self):
        self.sequence(sql_step("SELECT COUNT(*) AS n FROM customers"), answer_step("{s0r0c0} компаний.", claims=[claim("s0r0c0")]))
        result = self.run_case("eval_021")
        self.assertEqual(result["status"], "answer")
        self.assertEqual(result["data"][0]["result"]["rows"], [{"n": 3000}])
        self.assertIn("3000 компаний", result["text"])
        self.assertEqual([x["step"] for x in result["steps"]], ["model", "sql", "model", "check_answer"])
        self.assertIn("revenue_allocations", self.payload(0)["schema"])
        self.assertNotIn("expected_steps", self.payload(0))
        self.assertEqual(self.payload(1)["observations"][0]["result"]["rows"], [[3000]])

    def test_document_only_existing_case(self):
        self.sequence(search_step(query="возврат", kind="policy", effective_on="2026-10-01"),
                      answer_step("Запрос можно подать в течение 7 календарных дней после первого платежа.", [citation("s0d0q0", "7 календарных дней после первого платежа по новой подписке")]))
        result = self.run_case("eval_038")
        self.assertEqual(result["status"], "answer")
        self.assertIn("refund_v2.md", result["text"])
        self.assertIn("7 календарных дней", result["text"])
        self.assertEqual(result["data"][0]["documents"][0]["metadata"]["doc_id"], "policy_refund_v2")

    def test_document_date_drives_sql_existing_case(self):
        initial = search_step(doc_ids=["release_2_0"])
        question = CASES["eval_043"]["question"]
        def respond(**kwargs):
            payload = unpack_input(kwargs["input"])
            if not payload["observations"]:
                return self.reply(initial)
            if len(payload["observations"]) == 1:
                self.assertIn("день события входит в период после события", payload["semantic_layer"]["snapshot"]["rule"])
                self.assertIn("Явные границы пользователя имеют приоритет", payload["semantic_layer"]["snapshot"]["rule"])
                release = date.fromisoformat(payload["observations"][0]["documents"][0]["metadata"]["published_at"])
                periods = [Period(start=(release - timedelta(days=29)).isoformat(), end=(release - timedelta(days=1)).isoformat()),
                           Period(start=release.isoformat(), end=(release + timedelta(days=28)).isoformat())]
                sql = "SELECT SUM(CASE WHEN substr(created_at,1,10) BETWEEN ? AND ? THEN 1 ELSE 0 END) AS before, SUM(CASE WHEN substr(created_at,1,10) BETWEEN ? AND ? THEN 1 ELSE 0 END) AS after FROM support_tickets"
                return self.reply(sql_step(sql, [x for period in periods for x in (period.start, period.end)], periods, [measure("before", periods=[0]), measure("after", periods=[1])]))
            return self.reply(answer_step("После релиза {s0d0_published_at}: {s1r0c0} обращений до и {s1r0c1} после.", [citation("s0d0_published_at", "2026-02-15")], claims=[claim("s1r0c0", periods=["s1p0"]), claim("s1r0c1", periods=["s1p1"])]))
        self.api.responses.parse.side_effect = respond
        result = self.service.run(question)
        self.assertEqual(result["status"], "answer")
        self.assertEqual(result["data"][1]["result"]["rows"], [{"before": 206, "after": 891}])
        self.assertIn("206 обращений до и 891 после", result["text"])
        self.assertIn("release_2_0.md", result["text"])
        self.assertIn("support_tickets", result["sources"])

    def test_sql_then_documents_existing_case(self):
        self.sequence(sql_step("SELECT ROUND(SUM(CASE WHEN allocation_date BETWEEN '2026-06-01' AND '2026-06-30' THEN recognized_amount_rub ELSE 0 END),2) AS june, ROUND(SUM(CASE WHEN allocation_date BETWEEN '2026-07-01' AND '2026-07-31' THEN recognized_amount_rub ELSE 0 END),2) AS july FROM revenue_allocations WHERE plan=?", ["enterprise"], measures=[measure("june"), measure("july")]),
                      search_step(kind="tariff", plan="enterprise", published_between=Period(start="2026-07-01", end="2026-07-31")),
                      answer_step("Выручка изменилась с {s0r0c0} до {s0r0c1} ₽. Новая версия тарифа действует с {s1d0_valid_from}.", [citation("s1d0_valid_from", "2026-07-01")], claims=[claim("s0r0c0"), claim("s0r0c1")]))
        result = self.run_case("eval_041")
        self.assertEqual(result["status"], "answer")
        self.assertEqual(result["data"][0]["result"]["rows"], [{"june": 159005838.75, "july": 169823168.75}])
        self.assertEqual(result["data"][1]["documents"][0]["metadata"]["doc_id"], "tariff_enterprise_v3")
        self.assertEqual(len(self.payload(2)["observations"]), 2)

    def test_clarify_and_refuse(self):
        for action in ("clarify", "refuse"):
            with self.subTest(action=action):
                self.sequence(terminal_step(action))
                result = self.run_case("eval_019")
                self.assertEqual(result["status"], action)
                self.assertEqual(result["data"], [])

    def test_outside_snapshot_no_false_zero(self):
        self.sequence(sql_step("SELECT COALESCE(SUM(recognized_amount_rub),0) AS revenue FROM revenue_allocations WHERE allocation_date BETWEEN ? AND ?",
                               ["2027-01-01", "2027-01-31"], [Period(start="2027-01-01", end="2027-01-31")]))
        result = self.run_case("eval_022")
        self.assertEqual(result["reason"], "outside_snapshot")
        self.assertEqual(result["data"], [])
        self.assertEqual(self.api.responses.parse.call_count, 1)

    def test_invalid_sql_fails_closed(self):
        self.sequence(sql_step("WITH x AS (SELECT 1) DELETE FROM customers"))
        result = self.run_case("eval_058")
        self.assertEqual(result["status"], "report_tool_error")
        self.assertEqual(result["reason"], "access_denied")
        self.assertEqual(self.api.responses.parse.call_count, 1)

    def test_one_repair_for_unknown_column(self):
        bad = sql_step("SELECT COUNT(unknown_column) AS n FROM customers")
        self.sequence(bad, sql_step("SELECT COUNT(*) AS n FROM customers"), answer_step("{s1r0c0} компаний.", claims=[claim("s1r0c0")]))
        result = self.run_case("eval_021")
        self.assertEqual(result["status"], "answer")
        self.assertIn("unknown_column", self.payload(1)["previous_error"]["error"])
        self.assertEqual(result["data"][0]["result"]["rows"], [{"n": 3000}])

    def test_repeated_repairable_error_stops(self):
        bad = sql_step("SELECT COUNT(unknown_column) AS n FROM customers")
        self.sequence(bad, bad)
        result = self.run_case("eval_021")
        self.assertEqual(result["status"], "report_tool_error")
        self.assertEqual(self.api.responses.parse.call_count, 2)

    def test_llm_hallucination_rejected(self):
        self.sequence(sql_step("SELECT COUNT(*) AS n FROM customers"), answer_step("99999 компаний."), answer_step("88888 компаний.").answer)
        result = self.run_case("eval_021")
        self.assertEqual(result["reason"], "invalid_evidence")
        self.assertEqual(result["data"][0]["result"]["rows"], [{"n": 3000}])
        self.assertNotIn("99999", result["text"])

    def test_no_rows_and_all_null_report_no_result(self):
        for sql in ("SELECT customer_id FROM customers WHERE customer_id=-1",
                    "SELECT AVG(employee_count) AS avg FROM customers WHERE customer_id=-1"):
            with self.subTest(sql=sql):
                self.api.reset_mock()
                self.sequence(sql_step(sql), terminal_step("refuse", "Нет данных."))
                result = self.run_case("eval_021")
                self.assertEqual(result["status"], "refuse")
                self.assertEqual(self.payload(1)["previous_error"]["error"], "no_result")
                self.assertEqual(result["data"], [])

    def test_model_failure_keeps_sql_rows(self):
        self.sequence(sql_step("SELECT COUNT(*) AS n FROM customers"), TimeoutError())
        result = self.run_case("eval_021")
        self.assertEqual(result["status"], "partial_answer")
        self.assertEqual(result["data"][0]["result"]["rows"], [{"n": 3000}])

    def test_invalid_format_does_not_execute_and_preserves_usage(self):
        self.sequence({"action": "clarify", "sql": {"query": "SELECT * FROM customers", "parameters": [], "periods": [], "measures": []},
                       "search": None, "answer": None, "message": "test", "finish_after_tool": False})
        result = self.run_case("eval_019")
        self.assertEqual(result["reason"], "invalid_model_output")
        self.assertEqual(result["steps"][0]["usage"]["input_tokens"], 10)
        self.assertEqual(result["data"], [])

    def test_denied_access_no_api_call(self):
        result = self.run_case("eval_058", restricted=True)
        self.assertEqual(result["status"], "refuse")
        self.api.responses.parse.assert_not_called()

    def test_empty_search_and_bounded_execution(self):
        self.api.responses.parse.return_value = self.reply(search_step(doc_ids=["unknown"]))
        result = self.run_case("eval_038")
        self.assertEqual(result["reason"], "budget_exhausted")
        self.assertEqual(self.api.responses.parse.call_count, 7)
        self.assertEqual(self.payload(1)["previous_error"]["error"], "no_documents")
        self.assertEqual(self.payload(6)["remaining_tool_calls"], 0)

    def test_conversation_existing_correction_scenario(self):
        scenario = SCENARIOS["user_corrects_month"]["turns"]
        session = Conversation()
        sql = "SELECT ROUND(SUM(recognized_amount_rub),2) AS revenue FROM revenue_allocations WHERE allocation_date BETWEEN ? AND ?"
        self.sequence(sql_step(sql, ["2026-09-01", "2026-09-30"], [Period(start="2026-09-01", end="2026-09-30")], [measure("revenue", periods=[0])]),
                      answer_step("Выручка: {s0r0c0} ₽.", claims=[claim("s0r0c0", periods=["s0p0"])]),
                      sql_step(sql, ["2026-08-01", "2026-08-31"], [Period(start="2026-08-01", end="2026-08-31")], [measure("revenue", periods=[0])]),
                      answer_step("Выручка за август: {s0r0c0} ₽.", claims=[claim("s0r0c0", periods=["s0p0"])]))
        first = self.service.run(scenario[0]["question"], conversation=session)
        second = self.service.run(scenario[1]["question"], conversation=session)
        self.assertEqual(first["status"], "answer")
        self.assertEqual(second["data"][0]["result"]["rows"], [{"revenue": scenario[1]["expect"]["answer"]}])
        self.assertEqual(self.payload(2)["history"][0]["question"], scenario[0]["question"])
        self.assertEqual(self.payload(2)["observations"], [])
        self.assertEqual(Conversation().history(), [])
        with patch("llm_system.memory.monotonic", return_value=session._last + 90 * 60):
            self.assertEqual(session.history(), [])


if __name__ == "__main__":
    unittest.main()
