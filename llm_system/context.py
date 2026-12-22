from __future__ import annotations

import json


def compact_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def compact_catalog(entries: list[dict]) -> dict:
    columns = list(dict.fromkeys(key for entry in entries for key in entry))
    return {"columns": columns, "rows": [[entry.get(key) for key in columns] for entry in entries]}


def compact_observations(observations: list[dict]) -> list[dict]:
    compact = []
    for observation in observations:
        if observation["kind"] != "sql":
            compact.append(observation)
            continue
        result = observation["result"]
        columns = result["columns"]
        compact.append(observation | {
            "request": {key: value for key, value in observation["request"].items() if key != "periods"},
            "result": {
                "columns": columns,
                "rows": [[row[column] for column in columns] for row in result["rows"]],
                "sources": result["sources"],
            },
        })
    return compact
