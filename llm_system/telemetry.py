from __future__ import annotations

import os
from contextlib import contextmanager

from .pricing import token_counts


class Observation:
    def __init__(self, owner, span=None):
        self.owner, self.span = owner, span

    def update(self, **kwargs):
        if self.span is not None:
            try:
                self.span.update(**kwargs)
            except Exception as error:
                self.owner.errors.append(type(error).__name__)

    def score(self, name: str, value: float):
        if self.span is not None:
            try:
                self.span.score(name=name, value=value, data_type="NUMERIC")
            except Exception as error:
                self.owner.errors.append(type(error).__name__)


class Telemetry:
    def __init__(self, client=None):
        self.client = client
        self.errors = []

    @classmethod
    def from_environment(cls, enabled: bool = False):
        if not enabled:
            return cls()
        keys = [os.environ.get(name, "").strip() for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")]
        if not all(keys):
            raise ValueError("Установите LANGFUSE_PUBLIC_KEY и LANGFUSE_SECRET_KEY.")
        from langfuse import Langfuse
        client = Langfuse(public_key=keys[0], secret_key=keys[1], environment="llm-system", timeout=10)
        return cls(client)

    @contextmanager
    def span(self, name, kind="span", **kwargs):
        if self.client is None:
            yield Observation(self)
            return
        try:
            manager = self.client.start_as_current_observation(name=name, as_type=kind, **kwargs)
            span = manager.__enter__()
        except Exception as error:
            self.errors.append(type(error).__name__)
            yield Observation(self)
            return
        try:
            yield Observation(self, span)
        finally:
            try:
                manager.__exit__(None, None, None)
            except Exception as error:
                self.errors.append(type(error).__name__)

    def flush(self):
        if self.client is not None:
            try:
                self.client.flush()
            except Exception as error:
                self.errors.append(type(error).__name__)


def generation_fields(step: dict) -> dict:
    counts = token_counts(step.get("usage"))
    fields = {"model": step.get("model_actual") or step.get("model"),
              "metadata": {"duration_ms": step.get("duration_ms"), "error": step.get("error")}}
    if counts is not None:
        fields["usage_details"] = {"input": counts["input"] - counts["cached"] - counts["cache_write"],
                                   "input_cached": counts["cached"], "input_cache_write": counts["cache_write"],
                                   "output": counts["output"] - counts["reasoning"],
                                   "output_reasoning": counts["reasoning"], "total": counts["total"]}
    if step.get("estimated_cost_usd") is not None:
        fields["cost_details"] = {"total": step["estimated_cost_usd"]}
    if step.get("error"):
        fields.update(level="ERROR", status_message=step["error"])
    return fields
