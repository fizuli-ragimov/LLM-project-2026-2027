from __future__ import annotations

import json
from pathlib import Path

PRICES = Path(__file__).with_name("prices.json")


def load_prices(path: Path = PRICES) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def token_counts(usage: dict | None) -> dict | None:
    if not isinstance(usage, dict) or type(usage.get("input_tokens")) is not int or type(usage.get("output_tokens")) is not int:
        return None
    details = usage.get("input_tokens_details") or {}
    output = usage.get("output_tokens_details") or {}
    counts = {"input": usage["input_tokens"], "output": usage["output_tokens"],
              "cached": details.get("cached_tokens") or 0, "cache_write": details.get("cache_write_tokens") or 0,
              "reasoning": output.get("reasoning_tokens") or 0}
    if any(type(n) is not int or n < 0 for n in counts.values()):
        return None
    if counts["cached"] + counts["cache_write"] > counts["input"] or counts["reasoning"] > counts["output"]:
        return None
    counts["total"] = counts["input"] + counts["output"]
    return counts


def estimate_cost(model: str | None, usage: dict | None, prices: dict) -> float | None:
    counts = token_counts(usage)
    rates = prices.get("models", {}).get(model)
    if counts is None or rates is None:
        return None
    writes = (usage.get("input_tokens_details") or {}).get("cache_write_tokens_details") or {}
    long_write = writes.get("ttl_12h_tokens") or 0
    short_write = writes.get("ttl_30m_tokens")
    if short_write is None:
        short_write = counts["cache_write"] - long_write
    if any(type(n) is not int or n < 0 for n in (short_write, long_write)) or short_write + long_write != counts["cache_write"]:
        return None
    ordinary = counts["input"] - counts["cached"] - counts["cache_write"]
    input_cost = ordinary * rates["input"] + counts["cached"] * rates["cached"] + short_write * rates["write_30m"] + long_write * rates["write_12h"]
    output_cost = counts["output"] * rates["output"]
    if counts["input"] > rates.get("long_context_threshold", float("inf")):
        input_cost *= rates.get("long_input_multiplier", 1)
        output_cost *= rates.get("long_output_multiplier", 1)
    return round((input_cost + output_cost) / 1_000_000, 9)


def summarize_usage(steps: list[dict], prices: dict) -> dict:
    calls = [step for step in steps if step["step"] in ("model", "answer_repair", "evaluation")]
    totals = dict.fromkeys(("input", "output", "cached", "cache_write", "reasoning", "total"), 0)
    known_usage = known_cost = 0
    cost = 0.0
    for step in calls:
        usage = token_counts(step.get("usage"))
        if usage is not None:
            known_usage += 1
            for key, value in usage.items():
                totals[key] += value
        amount = step.get("estimated_cost_usd")
        if amount is not None:
            known_cost += 1
            cost += amount
    return {"model_calls": len(calls), "known_usage_calls": known_usage, "tokens": totals,
            "known_cost_calls": known_cost, "estimated_cost_usd": round(cost, 9) if known_cost == len(calls) else None,
            "known_cost_usd": round(cost, 9), "price_date": prices.get("as_of")}
