"""Local web interface for the analytics service."""

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from llm_system.database import AnalyticsDatabase
from llm_system.memory import Conversation
from llm_system.provider import OpenAIProvider
from llm_system.service import AnalyticsService
from llm_system.telemetry import Telemetry
from web.history import HISTORY_PATH, ChatHistory


STATIC = Path(__file__).parent / "static"


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: UUID | None = None


class WebChat:
    def __init__(self, history_path: Path):
        self.service = None
        self.history = ChatHistory(history_path)
        try:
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
        except Exception:
            self.history.close()
            raise

    def close(self):
        try:
            if self.service is not None:
                try:
                    self.service.telemetry.flush()
                finally:
                    self.service.database.close()
        finally:
            self.history.close()

    def read_chat(self, chat_id: UUID) -> list[dict]:
        if not self.history.exists(chat_id):
            raise HTTPException(404, "Диалог не найден.")
        return self.history.read_chat(chat_id)

    def answer(self, request: Question) -> dict:
        question = request.question.strip()
        if not question:
            raise HTTPException(422, "Введите вопрос.")
        if self.service is None:
            raise HTTPException(503, "Задайте OPENAI_API_KEY и перезапустите сервер.")

        session_id = request.session_id or uuid4()
        if request.session_id and not self.history.exists(session_id):
            raise HTTPException(404, "Диалог не найден.")
        conversation = self.history.restore_context(session_id) if request.session_id else Conversation()
        result = self.service.run(question, conversation=conversation)
        self.history.save_turn(session_id, question, result)
        return {**result, "session_id": str(session_id)}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # One worker owns SQLite and serializes access to conversation history.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="analytics") as worker:
        loop = asyncio.get_running_loop()
        history_path = Path(os.environ["LLM_WEB_HISTORY_PATH"]) if os.environ.get("LLM_WEB_HISTORY_PATH") else HISTORY_PATH
        chat = await loop.run_in_executor(worker, WebChat, history_path)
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


@app.get("/api/chats")
async def list_chats(request: Request):
    state = request.state
    return await asyncio.get_running_loop().run_in_executor(state.worker, state.chat.history.list_chats)


@app.get("/api/chats/{chat_id}")
async def read_chat(chat_id: UUID, request: Request):
    state = request.state
    return await asyncio.get_running_loop().run_in_executor(state.worker, state.chat.read_chat, chat_id)


@app.delete("/api/chats/{chat_id}", status_code=204)
async def delete_chat(chat_id: UUID, request: Request):
    state = request.state
    deleted = await asyncio.get_running_loop().run_in_executor(state.worker, state.chat.history.delete_chat, chat_id)
    if not deleted:
        raise HTTPException(404, "Диалог не найден.")
    return Response(status_code=204)
