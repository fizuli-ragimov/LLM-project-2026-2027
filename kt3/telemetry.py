"""Langfuse setup and usage fields for synthetic KT4 runs."""

import os


MANAGED_PROMPT_NAME = "llm_router"


def connect_langfuse(*, environment: str = "kt4-smoke"):
    keys = [os.environ.get(name, "").strip() for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")]
    if not all(keys):
        raise ValueError("Set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY in this shell.")
    try:
        from langfuse import Langfuse
    except ImportError as error:
        raise ValueError("Install requirements.txt before running with --trace-langfuse.") from error

    client = Langfuse(public_key=keys[0], secret_key=keys[1], environment=environment,
                      timeout=10, tracing_enabled=True, sample_rate=1.0)
    try:
        authorized = client.auth_check()
    except Exception as error:
        raise ValueError(f"Langfuse authorization check failed ({type(error).__name__}).") from None
    if not authorized:
        raise ValueError("Langfuse authorization check failed. Check project keys and region.")
    return client


def load_router_prompt(client, version: int):
    try:
        prompt = client.get_prompt(
            MANAGED_PROMPT_NAME, version=version, type="text",
            max_retries=0, fetch_timeout_seconds=10,
        )
    except Exception as error:
        raise ValueError(f"Could not load the requested Langfuse prompt version ({type(error).__name__}).") from None
    if prompt.name != MANAGED_PROMPT_NAME or prompt.version != version:
        raise ValueError("Langfuse returned a different prompt name or version.")
    return prompt


def langfuse_usage(usage: dict) -> dict[str, int] | None:
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    if input_tokens is None or output_tokens is None:
        return None
    cached = (usage.get("input_tokens_details") or {}).get("cached_tokens") or 0
    reasoning = (usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0
    return {
        "input": input_tokens - cached, "input_cached_tokens": cached,
        "output": output_tokens - reasoning, "output_reasoning_tokens": reasoning,
        "total": input_tokens + output_tokens,
    }
