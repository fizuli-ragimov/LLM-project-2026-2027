from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


def calendar_date(value: str) -> str:
    if date.fromisoformat(value).isoformat() != value:
        raise ValueError("Use ISO calendar dates YYYY-MM-DD.")
    return value


class Period(StrictModel):
    start: str
    end: str

    @model_validator(mode="after")
    def valid_dates(self):
        if calendar_date(self.end) < calendar_date(self.start):
            raise ValueError("Invalid period order.")
        return self


class Measure(StrictModel):
    column: str
    metric: str
    unit: str
    period_indices: list[int]
    dimensions: list[str]
    scope: str


class SQLRequest(StrictModel):
    query: str
    parameters: list[str | int | float | None]
    periods: list[Period]
    measures: list[Measure]

    @model_validator(mode="after")
    def valid_query(self):
        if not self.query.strip():
            raise ValueError("SQL is required.")
        names = [measure.column for measure in self.measures]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate measure columns.")
        for measure in self.measures:
            if not all(value.strip() for value in (measure.column, measure.metric, measure.unit, measure.scope)):
                raise ValueError("Measure metadata cannot be empty.")
            if len(set(measure.period_indices)) != len(measure.period_indices) or any(
                index < 0 or index >= len(self.periods) for index in measure.period_indices
            ):
                raise ValueError("Invalid measure period reference.")
            if len(set(measure.dimensions)) != len(measure.dimensions) or measure.column in measure.dimensions:
                raise ValueError("Invalid measure dimensions.")
        return self


class DocumentSearch(StrictModel):
    query: str
    doc_ids: list[str]
    kind: Literal["tariff", "policy", "release_note"] | None
    plan: Literal["basic", "pro", "enterprise"] | None
    effective_on: str | None
    published_between: Period | None
    order: Literal["relevance", "newest"]
    limit: int

    @model_validator(mode="after")
    def valid_search(self):
        if self.effective_on is not None:
            calendar_date(self.effective_on)
        if not 1 <= self.limit <= 5 or len(self.query) > 500 or len(self.doc_ids) > 24:
            raise ValueError("Invalid search limits.")
        return self


class NumericClaim(StrictModel):
    cell: str
    metric: str
    unit: str
    period_refs: list[str]
    dimension_refs: list[str]
    scope: str


class DocumentCitation(StrictModel):
    ref: str
    quote: str


class AnswerReply(StrictModel):
    template: str
    numeric_claims: list[NumericClaim]
    document_citations: list[DocumentCitation]
    complete: bool


class AgentStep(StrictModel):
    action: Literal["sql", "search", "answer", "clarify", "refuse"]
    sql: SQLRequest | None
    search: DocumentSearch | None
    answer: AnswerReply | None
    message: str
    finish_after_tool: bool

    @model_validator(mode="after")
    def consistent(self):
        for action in ("sql", "search", "answer"):
            if (getattr(self, action) is not None) != (self.action == action):
                raise ValueError("Exactly one payload must match the action.")
        if self.finish_after_tool and self.action not in ("sql", "search"):
            raise ValueError("Only tool actions can request finalization.")
        if not self.message.strip():
            raise ValueError("A concise message is required.")
        return self


class CompletionStep(StrictModel):
    action: Literal["answer", "continue"]
    answer: AnswerReply | None

    @model_validator(mode="after")
    def consistent(self):
        if (self.answer is not None) != (self.action == "answer"):
            raise ValueError("Only answer actions must supply an answer.")
        return self
