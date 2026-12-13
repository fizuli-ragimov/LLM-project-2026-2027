"""Check rendered answers for two routes using the visible rubric."""

from __future__ import annotations

import re
from math import isclose


PROFILES = {
    "eval_002": "monthly_revenue",
    "eval_022": "monthly_revenue",
    "eval_014": "release_tickets",
    "eval_043": "release_tickets",
}
SUPPORTED_PROFILES = frozenset(PROFILES.values())
NUMBER = r"[+-]?\d+(?:[.,]\d+)?"


def close(actual, expected, tolerance: float = 0.0) -> bool:
    return (
        isinstance(actual, (int, float))
        and not isinstance(actual, bool)
        and isinstance(expected, (int, float))
        and not isinstance(expected, bool)
        and isclose(actual, expected, rel_tol=0, abs_tol=tolerance)
    )


def amounts(text: str, pattern: str) -> list[float]:
    return [float(match.replace(",", ".")) for match in re.findall(pattern, text, re.IGNORECASE)]


def table_evidence(output: dict, period: str, expected_sources: set[str], field: str, value: float,
                   tolerance: float = 0.0) -> bool:
    return any(
        fact.get("kind") == "sql"
        and fact.get("period") == period
        and expected_sources <= set(fact.get("table_sources", []))
        and close(fact.get("values", {}).get(field), value, tolerance)
        for fact in output.get("facts", [])
    )


def score_answer(record: dict, output: dict) -> dict | None:
    profile = record.get("score_profile") or PROFILES.get(record.get("source_case_id", record["id"]))
    if profile is None:
        return None
    if profile not in SUPPORTED_PROFILES:
        raise ValueError(f"Unknown answer scoring profile: {profile!r}")

    gold = record["gold"]
    text = output.get("text") or ""
    sources = set(record["required_sources"])
    checks = {}
    visible_claims = {}
    source_checks = {}
    numeric_fields = []
    manual = []

    if profile == "monthly_revenue":
        period = gold["period"]
        visible_claims["value"] = amounts(text, rf"(?<![\w.,])({NUMBER})\s*(?:₽|RUB\b|руб[.\w]*)")
        value = visible_claims["value"]
        checks["value"] = len(value) == 1 and close(value[0], gold["value"], 1.0)
        checks["period"] = re.search(rf"(?<![\d-]){re.escape(period)}(?![\d-])", text) is not None
        checks["unit"] = bool(value)
        numeric_fields = ["value", "period", "unit"]
        source_checks["value"] = (
            table_evidence(output, period, sources, "value", value[0], 1.0)
            if len(value) == 1 else False
        )
    else:
        sql_expected = next(step["expected_result"] for step in record["expected_steps"] if step["step"] == "sql")
        before, after = [row["period"] for row in sql_expected["rows"]]
        tables = set(sql_expected["sources"])
        for field, period in (("before", before), ("after", after)):
            candidates = amounts(text, rf"{re.escape(period)}\s*[—–:\-]\s*({NUMBER})(?!\d|[.,]\d|%)")
            visible_claims[field] = candidates
            checks[field] = len(candidates) == 1 and close(candidates[0], gold[field])
            source_checks[field] = len(candidates) == 1 and table_evidence(
                output, period, tables, "ticket_count", candidates[0]
            )
        percent = amounts(text, rf"(?<![\w.,])({NUMBER})\s*%")
        visible_claims["change_percent"] = percent
        checks["change_percent"] = len(percent) == 1 and close(percent[0], gold["change_percent"], 0.1)
        # A percentage in the answer is verifiable against the two displayed, sourced counts.
        source_checks["change_percent"] = False
        if len(percent) == 1 and source_checks["before"] and source_checks["after"]:
            first, second = (visible_claims[key][0] for key in ("before", "after"))
            source_checks["change_percent"] = bool(first) and close(percent[0], (second - first) * 100 / first, 0.1)
        checks["periods"] = before in text and after in text
        checks["unit"] = bool(re.search(r"\bобращени[йяе]\b", text, re.IGNORECASE))
        numeric_fields = ["before", "after", "change_percent", "periods", "unit"]

        if "change_absolute" in gold:
            absolute = amounts(text, rf"\bна\s+({NUMBER})\s+обращени[йяе]\b")
            visible_claims["change_absolute"] = absolute
            checks["change_absolute"] = len(absolute) == 1 and close(absolute[0], gold["change_absolute"])
            source_checks["change_absolute"] = (
                len(absolute) == 1 and source_checks["before"] and source_checks["after"]
                and close(absolute[0], visible_claims["after"][0] - visible_claims["before"][0])
            )
            numeric_fields.append("change_absolute")
        if "release_date" in gold:
            date_match = re.search(
                r"(?:релиз\s+опубликован|дата\s+релиза\s*[:—–]?)\s+(\d{4}-\d{2}-\d{2})", text, re.IGNORECASE
            )
            shown_date = date_match[1] if date_match else None
            checks["release_date"] = shown_date == gold["release_date"]
            visible_claims["release_date"] = [shown_date] if shown_date else []
            source_checks["release_date"] = bool(shown_date) and any(
                doc.get("doc_id") in sources - tables and doc.get("published_at") == shown_date
                for step in output.get("steps", []) if step.get("step") == "retrieve_documents"
                for doc in step.get("result", {}).get("documents", [])
            )

        citations = [fact for fact in output.get("facts", []) if fact.get("kind") == "document"]
        checks["document_citation"] = all(
            any(
                fact.get("doc_id") == doc_id and fact.get("section") and fact.get("version") and fact.get("quote")
                and f"[{doc_id}, {fact['section']}]" in text
                and f"версия {fact['version']}" in text
                and fact["quote"] in text
                for fact in citations
            ) for doc_id in sources - tables
        )
        manual.append("Проверить смысл оговорки о причинности и отсутствие неподтверждённых выводов.")

    checks["sources"] = all(re.search(rf"(?<!\w){re.escape(source)}(?!\w)", text) for source in sources)
    items = []
    for item in record.get("answer_checklist", []):
        field = item["gold_pointer"].removeprefix("/")
        if field not in checks and field != "causality":
            manual.append(f"Проверить пункт {item['id']} ({item['gold_pointer']}).")
        items.append({
            "id": item["id"], "gold_pointer": item["gold_pointer"],
            "passed": checks.get(field), "present": bool(visible_claims.get(field)) if field in checks else None,
            "supported_by_trace": source_checks.get(field) if visible_claims.get(field) else None,
        })

    answered = output.get("status") in {"answer", "partial_answer"}
    automatic_complete = answered and all(checks.values())
    return {
        "profile": profile,
        "checks": checks,
        "checklist": items,
        "numeric_correct": answered and all(checks[field] for field in numeric_fields),
        "automatic_complete": automatic_complete,
        "complete": None if automatic_complete and manual else automatic_complete,
        "manual_review": manual,
        # Evidence coverage concerns detected rubric claims, not all semantic claims in arbitrary text.
        "trace_evidence": {
            "supported": sum(bool(source_checks[field]) for field, values in visible_claims.items() if values),
            "checked": sum(bool(values) for values in visible_claims.values()),
        },
    }


def summarize_answers(entries: list[dict]) -> dict:
    scores = [entry["answer_eval"] for entry in entries if entry.get("answer_eval") is not None]
    return {
        "scored": len(scores),
        "outside_scope": len(entries) - len(scores),
        "numeric_correct": sum(score["numeric_correct"] for score in scores),
        "automatic_complete": sum(score["automatic_complete"] for score in scores),
        "complete": sum(score["complete"] is True for score in scores),
        "manual_pending": sum(score["complete"] is None for score in scores),
        "trace_evidence_supported": sum(score["trace_evidence"]["supported"] for score in scores),
        "trace_evidence_checked": sum(score["trace_evidence"]["checked"] for score in scores),
    }
