"""Local web interface for the analytics service."""

import asyncio
import os
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from time import monotonic
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from llm_system.database import AnalyticsDatabase
from llm_system.memory import Conversation
from llm_system.provider import OpenAIProvider
from llm_system.service import AnalyticsService
from llm_system.telemetry import Telemetry


STATIC = Path(__file__).parent / "static"
MAX_SESSIONS = 128
SESSION_TTL_SECONDS = 90 * 60


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: UUID | None = None


class WebChat:
    def __init__(self):
        self.service = None
        self.sessions: OrderedDict[UUID, tuple[float, Conversation]] = OrderedDict()
        if os.environ.get("OPENAI_API_KEY", "").strip():
            provider = OpenAIProvider.from_environment()
            telemetry = Telemetry.from_environment(os.environ.get("LLM_WEB_TRACE") == "1")
            database = AnalyticsDatabase()
            try:
                self.service = AnalyticsService(database, provider, telemetry=telemetry)
            except Exception:
                database.close()
                telemetry.flush()
                raise

    def close(self):
        if self.service is not None:
            try:
                self.service.telemetry.flush()
            finally:
                self.service.database.close()

    def answer(self, request: Question) -> dict:
        question = request.question.strip()
        if not question:
            raise HTTPException(422, "Введите вопрос.")
        if self.service is None:
            raise HTTPException(503, "Задайте OPENAI_API_KEY и перезапустите сервер.")

        now = monotonic()
        while self.sessions and now - next(iter(self.sessions.values()))[0] >= SESSION_TTL_SECONDS:
            self.sessions.popitem(last=False)

        previous = self.sessions.pop(request.session_id, None)
        if previous is None:
            session_id = uuid4()
            conversation = Conversation()
        else:
            session_id = request.session_id
            conversation = previous[1]

        try:
            result = self.service.run(question, conversation=conversation)
        finally:
            self.sessions[session_id] = (monotonic(), conversation)
            if len(self.sessions) > MAX_SESSIONS:
                self.sessions.popitem(last=False)
        return {**result, "session_id": str(session_id)}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # One worker owns SQLite and serializes access to conversation history.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="analytics") as worker:
        loop = asyncio.get_running_loop()
        chat = await loop.run_in_executor(worker, WebChat)
        try:
            yield {"chat": chat, "worker": worker}
        finally:
            await loop.run_in_executor(worker, chat.close)


app = FastAPI(title="Аналитика", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/config")
def config(request: Request):
    service = request.state.chat.service
    return {
        "available": service is not None,
        "tracing": service is not None and service.telemetry.client is not None,
    }


@app.post("/api/ask")
async def ask(payload: Question, request: Request):
    state = request.state
    return await asyncio.get_running_loop().run_in_executor(state.worker, state.chat.answer, payload)
