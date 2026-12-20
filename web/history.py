"""Local SQLite storage for web conversations and their rendered answers."""

import json
import sqlite3
from pathlib import Path
from uuid import UUID

from llm_system.memory import Conversation
from llm_system.service import REFERENCE_TIME


HISTORY_PATH = Path(__file__).parent / "data" / "chat_history.sqlite3"


class ChatHistory:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        try:
            self.db.execute("PRAGMA foreign_keys = ON")
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS chats (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    last_turn_id INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY,
                    chat_id TEXT NOT NULL REFERENCES chats(id),
                    question TEXT NOT NULL,
                    result TEXT NOT NULL,
                    reference_time TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS turns_chat_id ON turns(chat_id, id);
            """)
        except Exception:
            self.db.close()
            raise

    def close(self):
        self.db.close()

    def list_chats(self) -> list[dict]:
        rows = self.db.execute("SELECT id, title FROM chats ORDER BY last_turn_id DESC")
        return [dict(row) for row in rows]

    def exists(self, chat_id: UUID) -> bool:
        return self.db.execute("SELECT 1 FROM chats WHERE id = ?", (str(chat_id),)).fetchone() is not None

    def read_chat(self, chat_id: UUID) -> list[dict]:
        rows = self.db.execute("SELECT question, result FROM turns WHERE chat_id = ? ORDER BY id", (str(chat_id),))
        return [{"question": row["question"], "result": json.loads(row["result"])} for row in rows]

    def delete_chat(self, chat_id: UUID) -> bool:
        params = (str(chat_id),)
        with self.db:
            self.db.execute("DELETE FROM turns WHERE chat_id = ?", params)
            deleted = self.db.execute("DELETE FROM chats WHERE id = ?", params)
            return deleted.rowcount == 1

    def restore_context(self, chat_id: UUID) -> Conversation:
        rows = self.db.execute("""
            SELECT question, result, reference_time FROM turns WHERE chat_id = ?
            ORDER BY id DESC LIMIT 6
        """, (str(chat_id),)).fetchall()
        conversation = Conversation()
        for row in reversed(rows):
            conversation.remember(row["question"], json.loads(row["result"]), row["reference_time"])
        return conversation

    def save_turn(self, chat_id: UUID, question: str, result: dict, reference_time: str = REFERENCE_TIME):
        chat_id = str(chat_id)
        title = " ".join(question.split())
        if len(title) > 80:
            title = title[:79].rstrip() + "…"
        with self.db:
            self.db.execute(
                "INSERT INTO chats (id, title, last_turn_id) VALUES (?, ?, 0) ON CONFLICT(id) DO NOTHING",
                (chat_id, title),
            )
            turn = self.db.execute(
                "INSERT INTO turns (chat_id, question, result, reference_time) VALUES (?, ?, ?, ?)",
                (chat_id, question, json.dumps(result, ensure_ascii=False), reference_time),
            )
            self.db.execute("UPDATE chats SET last_turn_id = ? WHERE id = ?", (turn.lastrowid, chat_id))
