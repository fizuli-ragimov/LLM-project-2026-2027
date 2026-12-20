from __future__ import annotations

import os
from time import perf_counter

from pydantic import ValidationError

from .context import compact_json

DEFAULT_MODEL = "gpt-6.2-sol"


class ModelError(RuntimeError):
    def __init__(self, code, message, metadata):
        super().__init__(message)
        self.code = code
        self.metadata = metadata


class OpenAIProvider:
    def __init__(self, client, model: str = DEFAULT_MODEL):
        self.client, self.model = client, model

    @classmethod
    def from_environment(cls):
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not key:
            raise ValueError("Set OPENAI_API_KEY before running the live LLM system.")
        try:
            from openai import OpenAI
        except ImportError as error:
            raise ValueError("Install requirements.txt (OpenAI SDK is missing).") from error
        model = os.environ.get("OPENAI_MODEL", DEFAULT_MODEL).strip()
        if not model:
            raise ValueError("OPENAI_MODEL must not be empty.")
        return cls(OpenAI(api_key=key, timeout=30.0, max_retries=0), model)

    def structured(self, instructions, payload, schema, *, timeout=30.0, context=None):
        started = perf_counter()
        metadata = {"model": self.model, "model_actual": None, "usage": None}
        try:
            model_input = compact_json(payload)
            if context is not None:
                model_input = [
                    {"role": "user", "content": compact_json(context)},
                    {"role": "user", "content": model_input},
                ]
            reply = self.client.responses.parse(
                model=self.model, instructions=instructions,
                input=model_input,
                reasoning={"effort": "low"}, max_output_tokens=3000,
                text_format=schema, store=False, timeout=min(30.0, timeout),
            )
        except Exception as error:
            metadata["duration_ms"] = round((perf_counter() - started) * 1000, 3)
            code = "invalid_model_output" if isinstance(error, ValidationError) else "model_error"
            if isinstance(error, TimeoutError) or type(error).__name__ == "APITimeoutError":
                code = "model_timeout"
            raise ModelError(code, f"Model call failed ({type(error).__name__}).", metadata) from error
        usage = getattr(reply, "usage", None)
        metadata.update(
            model_actual=getattr(reply, "model", None),
            usage=usage.model_dump() if hasattr(usage, "model_dump") else usage if isinstance(usage, dict) else None,
            duration_ms=round((perf_counter() - started) * 1000, 3),
        )
        try:
            parsed = schema.model_validate(reply.output_parsed)
        except (ValidationError, AttributeError) as error:
            raise ModelError("invalid_model_output", "Model returned invalid structured output.", metadata) from error
        return parsed, metadata
