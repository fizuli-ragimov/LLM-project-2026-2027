import unittest
from datetime import datetime

from eval.review_answers import summarize
from kt3.engine import SESSION_TTL, Session, run_turn
from kt3.run import quantiles
from kt3.tools import Corpus


AT = datetime.fromisoformat("2026-10-01T12:00:00+03:00")


class RulesFollowUpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = Corpus()
        cls.addClassCleanup(cls.corpus.db.close)

    def test_followup_changes_period_then_plan(self):
        session = Session()
        first = run_turn(self.corpus, "system", session, "Какая выручка Pro за сентябрь?", AT)
        second = run_turn(self.corpus, "system", session, "А за август?", AT)
        third = run_turn(self.corpus, "system", session, "А для Enterprise?", AT)

        self.assertEqual(first["status"], "answer")
        self.assertEqual(second["steps"][0]["input"]["windows"], [
            {"start": "2026-08-01", "end": "2026-08-31", "plan": "pro"},
        ])
        self.assertEqual(third["steps"][0]["input"]["windows"], [
            {"start": "2026-08-01", "end": "2026-08-31", "plan": "enterprise"},
        ])
        self.assertEqual(list(session.history)[-2:], ["а за август?", "а для enterprise?"])

    def test_followup_after_expiry_asks_for_context(self):
        session = Session()
        run_turn(self.corpus, "system", session, "Какая выручка Pro за сентябрь?", AT)
        result = run_turn(self.corpus, "system", session, "А за август?", AT + SESSION_TTL)

        self.assertEqual(result["reason"], "no_session_context")
        self.assertEqual(result["steps"], [])


class ReviewTest(unittest.TestCase):
    def test_counts_missing_answer_and_unsupported_extra_claim_separately(self):
        first = {"mode": "system", "repeat": 1, "id": "case-1", "expected_behavior": "answer",
                 "output": {"status": "answer"}, "checklist": [{"passed": True}], "claims": [
                     {"text": "required", "supported": True, "evidence": ["output.facts[0]"]},
                     {"text": "extra", "supported": False},
                 ]}
        second = {**first, "repeat": 2, "output": {"status": "refuse"}}
        report = summarize({"dataset": "holdout", "expected_rows": 2, "rows": [first, second]})
        metrics = report["modes"]["system"]

        self.assertEqual(metrics["overall"]["completeness_on_expected_answers"]["rate"], 0.5)
        self.assertEqual(metrics["overall"]["completeness_on_issued_answers"]["rate"], 1.0)
        self.assertEqual(metrics["overall"]["groundedness"]["rate"], 0.5)
        self.assertIsNone(metrics["by_repeat"][2]["groundedness"]["rate"])
        self.assertNotIn("required", str(report))

    def test_unreviewed_answer_cannot_be_reported_as_grounded(self):
        row = {"mode": "system", "repeat": 1, "id": "case-1", "expected_behavior": "answer",
               "output": {"status": "answer"}, "checklist": [{"passed": True}], "claims": None}
        with self.assertRaisesRegex(ValueError, "has not been reviewed"):
            summarize({"dataset": "visible", "expected_rows": 1, "rows": [row]})


class MeasurementTest(unittest.TestCase):
    def test_percentiles_keep_nearest_rank_for_even_sample(self):
        self.assertEqual(quantiles([4.0, 1.0, 3.0, 2.0]), {"p50_ms": 2.0, "p95_ms": 4.0})

