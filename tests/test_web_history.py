import os
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

try:
    from fastapi.testclient import TestClient
except ImportError as error:
    raise unittest.SkipTest("Install requirements-web.txt and httpx for web tests.") from error

from llm_system.provider import OpenAIProvider
from llm_system.schemas import Period
from test_llm_system import answer_step, citation, claim, measure, search_step, sql_step, terminal_step, unpack_input
from web.app import app


def revenue_steps(month, last_day):
    period = Period(start=f"2026-{month}-01", end=f"2026-{month}-{last_day}")
    sql = sql_step(
        "SELECT ROUND(SUM(recognized_amount_rub), 2) AS n FROM revenue_allocations "
        "WHERE allocation_date BETWEEN ? AND ?",
        [period.start, period.end], [period], [measure("n", unit="RUB", periods=[0])],
    )
    answer = answer_step("Выручка составила {s0r0c0} руб.", claims=[claim("s0r0c0", unit="RUB", periods=["s0p0"])])
    return sql, answer


class WebHistoryTest(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.path = Path(directory) / "history.sqlite3"
        self.enterContext(patch.dict(os.environ, {
            "OPENAI_API_KEY": "test-key", "LLM_WEB_TRACE": "0", "LLM_WEB_HISTORY_PATH": str(self.path),
        }))
        self.api = Mock()
        self.enterContext(patch.object(OpenAIProvider, "from_environment", return_value=OpenAIProvider(self.api)))

    def ask(self, client, question, *actions, session_id=None):
        self.api.responses.parse.side_effect = [
            SimpleNamespace(output_parsed=action, model="test-model", usage=None) for action in actions
        ]
        start = self.api.responses.parse.call_count
        response = client.post("/api/ask", json={"question": question, "session_id": session_id})
        self.assertEqual(response.status_code, 200, response.text)
        calls = self.api.responses.parse.call_args_list[start:]
        self.assertEqual(len(calls), len(actions))
        history = unpack_input(calls[0].kwargs["input"])["history"]
        return response.json(), [item["question"] for item in history]

    def test_ten_questions_context_and_history_survive_restart(self):
        september = "Какова признанная выручка за сентябрь 2026 года?"
        refund = "В течение какого срока можно запросить возврат после первого платежа?"
        nps = "Какой у нас был NPS за сентябрь 2026 года?"
        policy = search_step(doc_ids=["policy_refund_v2"], effective_on="2026-10-01")
        quote = citation("s0d0q0", "7 календарных дней после первого платежа по новой подписке")
        period = Period(start="2026-09-01", end="2026-09-30")
        annual = "В каких трёх регионах было больше всего компаний с активной годовой подпиской на 30 сентября?"
        region_sql = sql_step(
            "SELECT region, COUNT(DISTINCT s.customer_id) AS n FROM subscriptions s JOIN customers c USING (customer_id) "
            "WHERE billing_cycle = 'annual' AND started_at <= ? AND (ended_at IS NULL OR ended_at >= ?) "
            "GROUP BY region ORDER BY n DESC, region LIMIT 3",
            [period.end, period.end], measures=[measure("n", unit="компании", dimensions=["region"])],
        )
        region_answer = answer_step("{s0r0c0}: {s0r0c1}, {s0r1c0}: {s0r1c1}, {s0r2c0}: {s0r2c1}.", claims=[
            claim(f"s0r{index}c1", unit="компании", dimensions=[f"s0r{index}c0"]) for index in range(3)
        ])
        before = Period(start="2025-12-01", end="2026-02-28")
        after = Period(start="2026-03-01", end="2026-05-31")
        refund_sql = sql_step(
            "SELECT COUNT(CASE WHEN paid_at BETWEEN ? AND ? THEN 1 END) AS before, "
            "COUNT(CASE WHEN paid_at BETWEEN ? AND ? THEN 1 END) AS after "
            "FROM payments WHERE operation_type = 'refund' AND status = 'succeeded'",
            [before.start, before.end, after.start, after.end], [before, after],
            [measure("before", periods=[0]), measure("after", periods=[1])],
        )
        refund_answer = answer_step(
            "С даты {s0d0_valid_from} сравнение показало {s1r0c0} до и {s1r0c1} после.",
            [citation("s0d0_valid_from", "2026-03-01")],
            claims=[claim("s1r0c0", periods=["s1p0"]), claim("s1r0c1", periods=["s1p1"])],
        )
        cases = [
            (september, revenue_steps("09", "30"), "answer", "176577171.25"),
            (refund, (policy, answer_step("В течение 7 календарных дней.", [quote])), "answer", "7 календарных дней"),
            ("Я оплатил и передумал. Сколько дней осталось?", (policy, terminal_step(message="Когда вы заплатили?")),
             "clarify", "Когда вы заплатили?"),
            (nps, (terminal_step("refuse", "Данных об опросах нет."),), "refuse", "Данных об опросах нет."),
            (annual, (region_sql, region_answer), "answer", "moscow: 176, central: 136, volga: 119"),
            ("Как изменилось число успешных возвратов за три месяца до и после вступления правил в силу?",
             (policy, refund_sql, refund_answer), "answer", "15 до и 29 после"),
            ("Какая была выручка в апреле?", revenue_steps("04", "30"), "answer", "руб."),
            ("А в сентябре 2026 года?", revenue_steps("09", "30"), "answer", "176577171.25"),
        ]
        questions = []
        stored = []
        first_id = None
        with TestClient(app) as client:
            self.assertEqual(client.get("/api/chats").json(), [])
            for question, actions, status, expected in cases:
                result, context = self.ask(client, question, *actions, session_id=first_id)
                self.assertEqual(context, questions[-6:])
                self.assertEqual(result["status"], status)
                self.assertIn(expected, result["text"])
                first_id = result.pop("session_id")
                questions.append(question)
                stored.append({"question": question, "result": result})

            other, context = self.ask(client, "Есть ли данные о результатах опросов?",
                                      terminal_step("refuse", "Данных об опросах нет."))
            self.assertEqual(context, [])
            other_id = other["session_id"]
            self.assertNotEqual(first_id, other_id)
            self.assertEqual([chat["id"] for chat in client.get("/api/chats").json()], [other_id, first_id])

        calls = self.api.responses.parse.call_count
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}), TestClient(app) as client:
            self.assertFalse(client.get("/api/config").json()["available"])
            self.assertEqual(client.get(f"/api/chats/{first_id}").json(), stored)
            self.assertEqual(self.api.responses.parse.call_count, calls)

        with TestClient(app) as client:
            result, context = self.ask(client, "А за август?", *revenue_steps("08", "31"), session_id=first_id)
            self.assertEqual(context, questions[-6:])
            self.assertEqual(result["session_id"], first_id)
            self.assertEqual(result["status"], "answer")
            chats = client.get("/api/chats").json()
            self.assertEqual(chats[0], {"id": first_id, "title": september})
            self.assertEqual(len(client.get(f"/api/chats/{first_id}").json()), 9)

    def test_unknown_chat_and_invalid_questions_leave_history_empty(self):
        unknown = str(uuid4())
        with TestClient(app) as client:
            self.assertEqual(client.get(f"/api/chats/{unknown}").status_code, 404)
            self.assertEqual(client.post("/api/ask", json={"question": "Вопрос", "session_id": unknown}).status_code, 404)
            self.assertEqual(client.post("/api/ask", json={"question": "  "}).status_code, 422)
            self.assertEqual(client.get("/api/chats").json(), [])
        self.api.responses.parse.assert_not_called()

    def test_delete_removes_only_selected_chat_and_its_turns(self):
        question = "Какая была выручка за сентябрь?"
        with TestClient(app) as client:
            deleted, _ = self.ask(client, question, *revenue_steps("09", "30"))
            deleted_id = deleted["session_id"]
            self.ask(client, "А за август?", *revenue_steps("08", "31"), session_id=deleted_id)
            kept, _ = self.ask(client, question, *revenue_steps("09", "30"))
            kept_id = kept["session_id"]
            calls = self.api.responses.parse.call_count
            response = client.delete(f"/api/chats/{deleted_id}")
            self.assertEqual(response.status_code, 204, response.text)
            self.assertEqual(client.get(f"/api/chats/{deleted_id}").status_code, 404)
            self.assertEqual(client.delete(f"/api/chats/{deleted_id}").status_code, 404)
            self.assertEqual(client.post("/api/ask", json={"question": "А за октябрь?", "session_id": deleted_id}).status_code, 404)
            self.assertEqual(self.api.responses.parse.call_count, calls)

        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT chat_id FROM turns").fetchall(), [(kept_id,)])

        with TestClient(app) as client:
            self.assertEqual([chat["id"] for chat in client.get("/api/chats").json()], [kept_id])
            self.assertEqual(client.get(f"/api/chats/{deleted_id}").status_code, 404)
            self.assertEqual(len(client.get(f"/api/chats/{kept_id}").json()), 1)
            reply, context = self.ask(client, "А за август?", *revenue_steps("08", "31"), session_id=kept_id)
            self.assertEqual(context, [question])
            self.assertEqual(reply["session_id"], kept_id)
            self.assertIn("191963321.25", reply["text"])

    def test_delete_works_without_model_key_and_unknown_id_is_harmless(self):
        with TestClient(app) as client:
            reply, _ = self.ask(client, "Есть ли данные об опросах?", terminal_step("refuse", "Данных нет."))
        chat_id = reply["session_id"]
        calls = self.api.responses.parse.call_count
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}), TestClient(app) as client:
            self.assertEqual(client.delete(f"/api/chats/{uuid4()}").status_code, 404)
            self.assertEqual(client.get(f"/api/chats/{chat_id}").status_code, 200)
            self.assertEqual(client.delete(f"/api/chats/{chat_id}").status_code, 204)
            self.assertEqual(client.get("/api/chats").json(), [])
        self.assertEqual(self.api.responses.parse.call_count, calls)
