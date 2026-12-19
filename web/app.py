"""Local web interface for the KT4 analytics prototype."""

import asyncio
import os
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from time import monotonic
from typing import Literal
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from kt3.engine import MAX_INPUT, SESSION_TTL, Session, run_turn
from kt3.llm_planner import LLMPlanner, PROMPT_FILE as PLANNER_PROMPT
from kt3.llm_router import LLMRouter
from kt3.telemetry import connect_langfuse
from kt3.tools import Corpus

STATIC = Path(__file__).parent / "static"
REFERENCE_TIME = datetime.fromisoformat("2026-10-01T12:00:00+03:00")
MAX_SESSIONS = 128
Mode = Literal["system", "llm_router", "llm_planner", "baseline"]


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_INPUT)
    mode: Mode = "system"
    session_id: UUID | None = None


class Demo:
    def __init__(self):
        self.router = LLMRouter.from_environment() if os.environ.get("OPENAI_API_KEY", "").strip() else None
        self.tracer = connect_langfuse(environment="kt4-web") if os.environ.get("KT4_WEB_TRACE") == "1" else None
        self.planner = None
        if self.router:
            self.router.tracer = self.tracer
            self.planner = LLMPlanner(self.router.client, PLANNER_PROMPT.read_text(encoding="utf-8"), self.tracer)
        self.corpus = Corpus()
        self.sessions: OrderedDict[tuple[UUID, Mode], tuple[float, Session]] = OrderedDict()

    def close(self):
        try:
            if self.tracer:
                self.tracer.flush()
        finally:
            self.corpus.db.close()

    def answer(self, request: Question) -> dict:
        question = request.question.strip()
        if not question:
            raise HTTPException(422, "Введите вопрос.")
        if request.mode in ("llm_router", "llm_planner") and self.router is None:
            raise HTTPException(503, "Для LLM-режима нужен OPENAI_API_KEY в окружении сервера.")

        now = monotonic()
        while self.sessions and now - next(iter(self.sessions.values()))[0] >= SESSION_TTL.total_seconds():
            self.sessions.popitem(last=False)
        session_id = request.session_id or uuid4()
        key = (session_id, request.mode)
        previous = self.sessions.pop(key, None)
        session = previous[1] if previous else Session()

        if request.mode == "llm_router":
            result = self.router.run(self.corpus, session, question, REFERENCE_TIME,
                                     trace_context={"dataset": "web_demo"})
        elif request.mode == "llm_planner":
            result = self.planner.run(self.corpus, session, question, REFERENCE_TIME)
        else:
            result = self.run_rules(request.mode, session, question)
        self.sessions[key] = (monotonic(), session)
        if len(self.sessions) > MAX_SESSIONS:
            self.sessions.popitem(last=False)
        return {"session_id": str(session_id), "mode": request.mode, **result}

    def run_rules(self, mode: Mode, session: Session, question: str) -> dict:
        if self.tracer is None:
            return run_turn(self.corpus, mode, session, question, REFERENCE_TIME)

        with self.tracer.start_as_current_observation(
            name=f"{mode}_request", as_type="chain",
            input={"question": question, "reference_time": REFERENCE_TIME.isoformat()},
        ) as span:
            result = run_turn(self.corpus, mode, session, question, REFERENCE_TIME, tracer=self.tracer)
            result["trace_id"] = self.tracer.get_current_trace_id()
            steps = result["steps"]
            span.update(
                output={key: result[key] for key in ("text", "status", "reason", "facts", "state")},
                metadata={
                    "dataset": "web_demo", "mode": mode, "trace_id": result["trace_id"],
                    "duration_ms": result["duration_ms"], "status": result["status"],
                    "step_count": len(steps), "tool_call_count": len(steps),
                    "tool_error_count": sum("error" in step for step in steps),
                    "model_cost_usd": 0, "model_cost_known": True,
                },
                level="ERROR" if result["status"].startswith("report_") else None,
            )
        return result


@asynccontextmanager
async def lifespan(app: FastAPI):
    # The worker owns the SQLite connection and serializes access to dialog state.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="analytics") as worker:
        loop = asyncio.get_running_loop()
        app.state.worker = worker
        app.state.demo = await loop.run_in_executor(worker, Demo)
        try:
            yield
        finally:
            await loop.run_in_executor(worker, app.state.demo.close)


app = FastAPI(title="Аналитика", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/config")
def config(request: Request):
    demo = request.app.state.demo
    return {"llm_available": demo.router is not None, "tracing": demo.tracer is not None}


@app.post("/api/ask")
async def ask(payload: Question, request: Request):
    state = request.app.state
    return await asyncio.get_running_loop().run_in_executor(state.worker, state.demo.answer, payload)
