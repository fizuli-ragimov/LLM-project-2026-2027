from __future__ import annotations

import re
from string import Formatter

from .schemas import AnswerReply, SQLRequest

NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def validate_measures(request: SQLRequest, result: dict):
    columns = set(result["columns"])
    measures = {measure.column: measure for measure in request.measures}
    for measure in measures.values():
        if measure.column not in columns or not set(measure.dimensions) <= columns:
            raise ValueError(f"Unknown metric or dimension column: {measure.column}.")
        if set(measure.dimensions) & measures.keys():
            raise ValueError("A metric cannot be a dimension column.")
        if any(row[measure.column] is not None and type(row[measure.column]) not in (int, float) for row in result["rows"]):
            raise ValueError(f"Metric column {measure.column} must contain numbers or NULL.")
    numeric = {column for column in columns if any(type(row[column]) in (int, float) for row in result["rows"])}
    dimensions = {dimension for measure in measures.values() for dimension in measure.dimensions}
    if numeric - measures.keys() - dimensions:
        raise ValueError(f"Undeclared numeric columns: {', '.join(sorted(numeric - measures.keys() - dimensions))}.")


def collect_evidence(observations: list[dict]):
    fields, field_sources, measures, documents = {}, {}, {}, {}
    for observation in observations:
        prefix = observation["id"]
        if observation["kind"] == "sql":
            result = observation["result"]
            columns = result["columns"]
            specs = {spec["column"]: spec for spec in observation["request"]["measures"]}
            for i, row in enumerate(result["rows"]):
                for j, column in enumerate(columns):
                    cell = f"{prefix}r{i}c{j}"
                    fields[cell] = row[column]
                    field_sources[cell] = result["sources"]
                    if column in specs:
                        spec = specs[column]
                        dimensions = {f"{prefix}r{i}c{columns.index(name)}": row[name] for name in spec["dimensions"]}
                        periods = {f"{prefix}p{k}": observation["periods"][k] for k in spec["period_indices"]}
                        measures[cell] = {"kind": "sql", "cell": cell, "column": column, "metric": spec["metric"],
                                          "unit": spec["unit"], "scope": spec["scope"], "value": row[column],
                                          "periods": periods, "dimensions": dimensions, "sources": result["sources"]}
            for i, period in enumerate(observation["periods"]):
                for boundary in ("start", "end"):
                    fields[f"{prefix}p{i}_{boundary}"] = period[boundary]
        else:
            for i, document in enumerate(observation["documents"]):
                ref = f"{prefix}d{i}"
                meta = document["metadata"]
                base = {"kind": "document", "doc_id": meta["doc_id"], "path": document["path"], "version": meta["version"]}
                for j, section in enumerate(document["sections"]):
                    key = f"{ref}q{j}"
                    documents[key] = base | {"section": section["heading"], "text": section["text"]}
                for key in ("published_at", "valid_from", "valid_to", "version", "title"):
                    if meta.get(key):
                        field = f"{ref}_{key}"
                        documents[field] = base | {"section": key, "text": meta[key]}
    return fields, field_sources, measures, documents


def render_answer(answer: AnswerReply, observations: list[dict]) -> tuple[str, list[str], list[dict]]:
    fields, field_sources, measures, documents = collect_evidence(observations)
    facts, sources, allowed_numbers, cited = [], [], set(), set()
    for citation in answer.document_citations:
        doc = documents.get(citation.ref)
        quote = citation.quote.strip()
        section_ref = bool(re.search(r"q\d+$", citation.ref))
        if doc is None or not quote or len(quote) > 400 or quote not in doc["text"] or (
            section_ref and len(quote) < min(12, len(doc["text"]))
        ) or (not section_ref and quote != doc["text"]):
            raise ValueError(f"Citation not found in the cited section: {citation.ref}.")
        if (citation.ref, quote) not in cited:
            cited.add((citation.ref, quote))
            facts.append({k: v for k, v in doc.items() if k != "text"} | {"ref": citation.ref, "quote": quote})
            sources.append(f'{doc["path"]} (версия {doc["version"]}, раздел: {doc["section"]})')
            allowed_numbers.update(NUMBER.findall(quote))
            fields[citation.ref] = quote if citation.ref not in fields else fields[citation.ref]
    claims = {}
    for claim in answer.numeric_claims:
        fact = measures.get(claim.cell)
        if fact is None or claim.cell in claims:
            raise ValueError(f"Unknown or duplicate numerical claim: {claim.cell}.")
        if (claim.metric, claim.unit, claim.scope) != (fact["metric"], fact["unit"], fact["scope"]):
            raise ValueError(f"Metric, unit or scope mismatch: {claim.cell}.")
        if set(claim.period_refs) != set(fact["periods"]) or set(claim.dimension_refs) != set(fact["dimensions"]):
            raise ValueError(f"Period or dimension mismatch: {claim.cell}.")
        claims[claim.cell] = fact
    parts, used_sql, used_measures = [], set(), set()
    for literal, field, spec, conversion in Formatter().parse(answer.template):
        if set(NUMBER.findall(literal)) - allowed_numbers:
            raise ValueError("Numeric text must appear in an exact document quotation or use SQL references.")
        parts.append(literal)
        if field is None:
            continue
        if field not in fields or spec or conversion:
            raise ValueError(f"Unknown or invalid evidence reference: {field}.")
        value = fields[field]
        parts.append("нет значения" if value is None else str(value))
        if field in field_sources:
            used_sql.add(field)
            sources.extend(field_sources[field])
        if field in measures:
            if field not in claims:
                raise ValueError(f"Missing numerical claim: {field}.")
            used_measures.add(field)
    if set(claims) != used_measures:
        raise ValueError("Numerical claims must actually appear in the answer.")
    text = "".join(parts).strip()
    if not text or not (used_sql or cited):
        raise ValueError("Answer requires SQL cells or verified document citations.")
    facts.extend(fact for cell, fact in claims.items() if cell in used_measures)
    for field in sorted(used_sql - used_measures):
        facts.append({"kind": "sql_dimension", "cell": field, "value": fields[field], "sources": field_sources[field]})
    sources = list(dict.fromkeys(sources))
    return text + "\nИсточники: " + "; ".join(sources) + ".", sources, facts
