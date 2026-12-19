import json
import unittest
from contextlib import contextmanager, nullcontext
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

from kt3.engine import SESSION_TTL, Session, run_turn
from kt3.llm_router import LLMRouter, PROMPT_FILE, RoutingReply
from kt3.router_replay import replay
from kt3.router_smoke import run_release_smoke
from kt3.run import ROUTER_MODE, measure, summarize
from kt3.tools import Corpus


AT = datetime.fromisoformat("2026-10-01T12:00:00+03:00")
USAGE = {"input_tokens": 100, "output_tokens": 20}


def reply(action, period=None, plan=None, release_version=None, comparison_days=None):
    output = RoutingReply(action=action, period=period, plan=plan,
                          release_version=release_version, comparison_days=comparison_days)
    return SimpleNamespace(output_parsed=output, usage=USAGE, model="test-model")


class RoutingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = Corpus()

    @classmethod
    def tearDownClass(cls):
        cls.corpus.db.close()

    def setUp(self):
        self.api = Mock()
        self.stream_result = Mock()
        self.api.responses.stream.side_effect = self.make_stream
        self.router = LLMRouter(self.api, "fake", PROMPT_FILE.read_text(encoding="utf-8"))
        self.session = Session()

    @contextmanager
    def make_stream(self, **kwargs):
        result = self.stream_result()
        class RecordedStream:
            def __iter__(self):
                yield SimpleNamespace(type="response.created")
                yield SimpleNamespace(type="response.output_text.delta", delta="")
                yield SimpleNamespace(type="response.output_text.delta", delta="{")
                yield SimpleNamespace(type="response.output_text.delta", delta="}")
            def get_final_response(self):
                return result
        yield RecordedStream()

    def run_question(self, question, at=AT, **options):
        return measure(self.corpus, ROUTER_MODE, self.session, question, at.isoformat(), 0.05,
                       router=self.router, **options)

    def test_rephrasing_uses_same_sql_and_answer_as_rules(self):
        self.stream_result.side_effect = [
            reply("monthly_revenue", "2026-08", "pro"),
            reply("monthly_revenue", "2026-08", "pro"),
        ]
        original = "Какая выручка по тарифу Pro за август 2026 года?"
        direct = self.run_question(original)
        paraphrase = "Сколько мы заработали на Pro в августе 2026 года?"
        rephrased = self.run_question(paraphrase)
        rules = run_turn(self.corpus, "system", Session(), original, AT)
        self.assertEqual(rephrased["status"], "answer")
        self.assertEqual(rephrased["answer"], direct["answer"])
        self.assertEqual(rephrased["answer"], rules["answer"])
        self.assertEqual([step["step"] for step in rephrased["steps"]], ["route_llm", "sql"])
        self.assertEqual(rephrased["steps"][1]["input"], rules["steps"][0]["input"])
        self.assertEqual(rephrased["facts"][0]["step_index"], 1)
        self.assertIn("Тариф Pro", rephrased["text"])
        self.assertEqual(json.loads(self.api.responses.stream.call_args.kwargs["input"])["question"], paraphrase)

    def test_tariff_price_uses_model_parameters_and_can_be_replayed(self):
        question = "Во сколько обходится одна лицензия Pro в месяц?"
        self.stream_result.return_value = reply("tariff_price", plan="pro")

        result = self.run_question(question)

        self.assertEqual(result["status"], "answer")
        self.assertEqual([step["step"] for step in result["steps"]], ["route_llm", "retrieve_documents"])
        self.assertEqual(result["steps"][1]["input"]["plan"], "pro")
        self.assertEqual(result["facts"][0]["doc_id"], "tariff_pro_v3")
        self.assertIn("900 рублей", result["text"])
        self.assertTrue(replay({"question": question, "output": result})["text_matches"])

    def test_followup_changes_only_the_period(self):
        self.stream_result.side_effect = [
            reply("monthly_revenue", "2026-08", "pro"),
            reply("update_period", "2026-09"),
        ]
        self.run_question("Какая выручка за август по Pro?")
        result = self.run_question("А за сентябрь?", AT + timedelta(minutes=1))
        self.assertTrue(result["state"]["user_corrected"])
        self.assertEqual(result["state"]["before"]["period"], "2026-08")
        self.assertEqual(result["state"]["after"], {"metric": "revenue", "period": "2026-09", "plan": "pro"})
        self.assertEqual(result["steps"][1]["input"]["windows"][0]["plan"], "pro")
        self.assertEqual(result["steps"][1]["input"]["windows"][0]["start"], "2026-09-01")

    def test_missing_month_is_clarified_and_can_be_supplied(self):
        self.stream_result.side_effect = [
            reply("monthly_revenue", plan="pro"),
            reply("update_period", "2026-09"),
        ]
        first = self.run_question("Сколько мы заработали на Pro?")
        self.assertEqual(first["status"], "clarify")
        self.assertEqual([step["step"] for step in first["steps"]], ["route_llm"])
        after = self.run_question("В сентябре.")
        self.assertEqual(after["status"], "answer")
        self.assertEqual(after["state"]["after"]["plan"], "pro")

    def test_expired_state_is_not_used(self):
        self.stream_result.side_effect = [
            reply("monthly_revenue", "2026-08", "pro"),
            reply("update_period", "2026-09"),
        ]
        self.run_question("Какая выручка за август по Pro?")
        result = self.run_question("А за сентябрь?", AT + SESSION_TTL)
        self.assertEqual(result["reason"], "no_session_context")
        self.assertIsNone(result["state"]["before"])
        self.assertEqual([step["step"] for step in result["steps"]], ["route_llm"])

    def test_invalid_period_does_not_call_sql(self):
        self.stream_result.return_value = reply("monthly_revenue", "2026-13", "pro")
        result = self.run_question("Какая выручка по Pro?")
        self.assertEqual(result["reason"], "invalid_period")
        self.assertEqual([step["step"] for step in result["steps"]], ["route_llm"])

    def test_release_phrasings_use_same_document_and_sql_windows(self):
        self.stream_result.side_effect = [
            reply("release_tickets", release_version="2.0", comparison_days=29),
            reply("release_tickets", release_version="2.0"),
        ]
        report = run_release_smoke(self.router, self.corpus)
        self.assertTrue(report["passed"], report["cases"])
        cases = report["cases"]
        self.assertEqual(cases[0]["output"]["answer"], cases[1]["output"]["answer"])
        question = cases[0]["question"]
        rules = run_turn(self.corpus, "system", Session(), question, AT)
        self.assertEqual(cases[0]["output"]["answer"], rules["answer"])
        self.assertEqual(cases[0]["output"]["steps"][2]["input"], rules["steps"][1]["input"])
        for case in cases:
            self.assertIn("Изменение числа обращений: +332,52%.", case["output"]["text"])
            self.assertIn("Релиз опубликован 2026-02-15.", case["output"]["text"])
            self.assertIn("Абсолютное изменение на +685 обращений.", case["output"]["text"])
            self.assertEqual(case["output"]["answer"]["change_absolute"], 685)
        self.assertEqual(cases[1]["output"]["steps"][1]["result"]["documents"][0]["published_at"], "2026-02-15")

    def test_missing_release_is_clarified_without_tools(self):
        self.stream_result.return_value = reply("release_tickets")
        result = self.run_question("Обращений после обновления стало больше?")
        self.assertEqual(result["reason"], "missing_release")
        self.assertEqual([step["step"] for step in result["steps"]], ["route_llm"])

    def test_invalid_release_window_does_not_call_tools(self):
        self.stream_result.return_value = reply("release_tickets", release_version="2.0", comparison_days=0)
        result = self.run_question("Сравни обращения вокруг релиза 2.0.")
        self.assertEqual(result["reason"], "invalid_window")
        self.assertEqual([step["step"] for step in result["steps"]], ["route_llm"])

    def test_invalid_output_preserves_known_usage(self):
        self.stream_result.return_value = SimpleNamespace(output_parsed=None, usage=USAGE)
        result = self.run_question("Какая выручка?")
        self.assertEqual(result["reason"], "invalid_model_output")
        self.assertGreater(result["model_cost_usd"], 0)

    def test_ttft_records_first_text_delta_in_langfuse_and_output(self):
        self.stream_result.return_value = reply("clarify")
        root, generation = Mock(), Mock()
        tracer = Mock()
        tracer.start_as_current_observation.side_effect = [nullcontext(root), nullcontext(generation)]
        tracer.get_current_trace_id.return_value = "trace"
        self.router.tracer = tracer
        with patch("kt3.llm_router.perf_counter", side_effect=[1.0, 1.1, 1.35, 1.6, 1.7]):
            result = self.run_question("Какая выручка?")
        self.assertEqual(result["ttft_ms"], 250.0)
        self.assertEqual(result["steps"][0]["ttft_ms"], 250.0)
        self.assertEqual(root.update.call_args.kwargs["metadata"]["ttft_ms"], 250.0)
        self.assertFalse(root.update.call_args.kwargs["metadata"]["analyst_recommended"])
        self.assertIsNotNone(generation.update.call_args.kwargs["completion_start_time"])
        self.assertEqual(generation.update.call_args.kwargs["metadata"]["ttft_ms"], 250.0)

    def test_timeout_keeps_cost_unknown(self):
        self.stream_result.side_effect = TimeoutError
        result = self.run_question("Какая выручка?")
        self.assertEqual(result["status"], "report_model_error")
        self.assertIsNone(result["model_cost_usd"])
        self.assertIsNone(result["ttft_ms"])
        summary = summarize([{"output": result, "step_eval": [], "behavior_matches": False}])
        self.assertIsNone(summary["model_cost_usd"])
        self.assertEqual(summary["unknown_model_cost_count"], 1)

    def test_restricted_request_skips_api_and_sql(self):
        result = self.run_question("Какая выручка?", restricted=True)
        self.assertEqual(result["reason"], "access_denied")
        self.assertEqual(result["model_cost_usd"], 0)
        self.assertEqual(result["steps"], [])
        self.assertFalse(result["analyst_recommended"])
        self.api.responses.stream.assert_not_called()

    def test_unsupported_request_recommends_an_analyst_and_traces_it(self):
        self.stream_result.return_value = reply("unsupported")
        root, generation = Mock(), Mock()
        tracer = Mock()
        tracer.start_as_current_observation.side_effect = [nullcontext(root), nullcontext(generation)]
        self.router.tracer = tracer
        result = self.run_question("Сравни выручку по регионам")
        self.assertEqual(result["status"], "refuse")
        self.assertIn("обратитесь к аналитику", result["text"])
        self.assertTrue(result["analyst_recommended"])
        self.assertTrue(root.update.call_args.kwargs["metadata"]["analyst_recommended"])


if __name__ == "__main__":
    unittest.main()
