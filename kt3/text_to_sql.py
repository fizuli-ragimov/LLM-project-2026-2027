"""Read-only Text-to-SQL over daily aggregates from the synthetic support corpus."""

import math
import re
import sqlite3
from contextlib import closing
from time import perf_counter

from kt3.tools import DATA_END, DATA_START, LIMITS, ToolError


TABLE = "support_daily"
COLUMNS = {"day", "region", "segment", "category", "status", "ticket_count"}
FUNCTIONS = {"sum", "count", "avg", "min", "max", "round", "coalesce", "nullif", "date", "substr", "strftime"}
MAX_ROWS = 25
MAX_COLUMNS = 8
SELECT = re.compile(r"(?:SELECT|WITH)\b", re.IGNORECASE)
DAILY_AGGREGATES = """
    SELECT substr(t.created_at, 1, 10), c.region, c.segment, t.category, t.status, COUNT(*)
    FROM support_tickets AS t JOIN customers AS c USING (customer_id)
    WHERE substr(t.created_at, 1, 10) BETWEEN ? AND ?
    GROUP BY 1, 2, 3, 4, 5
"""


def select_support(corpus_db: sqlite3.Connection, sql: str) -> dict:
    sql = sql.strip()
    if len(sql) > 4000 or not SELECT.match(sql):
        raise ToolError("sql_rejected", "Допускается один запрос чтения агрегатов обращений.")
    try:
        with closing(sqlite3.connect(":memory:")) as db:
            db.row_factory = sqlite3.Row
            db.execute("CREATE TABLE support_daily (day TEXT, region TEXT, segment TEXT, category TEXT, "
                       "status TEXT, ticket_count INTEGER)")
            daily = corpus_db.execute(DAILY_AGGREGATES, (DATA_START.isoformat(), DATA_END.isoformat()))
            db.executemany("INSERT INTO support_daily VALUES (?, ?, ?, ?, ?, ?)", daily)
            db.commit()
            db.execute("PRAGMA query_only = ON")
            return _read_aggregates(db, sql)
    except sqlite3.Error as error:
        raise ToolError("tool_error", "Не удалось подготовить агрегаты обращений.") from error


def _read_aggregates(db: sqlite3.Connection, sql: str) -> dict:
    read_table = False

    def authorize(action, name, argument, database, source):
        nonlocal read_table
        if action == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ and name == TABLE and database in ("main", None) and (
            argument in COLUMNS or argument == ""
        ):
            read_table = True
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION and argument in FUNCTIONS:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    deadline = perf_counter() + LIMITS["sql"][1]
    db.set_authorizer(authorize)
    db.set_progress_handler(lambda: int(perf_counter() >= deadline), 1000)
    try:
        cursor = db.execute(sql)
        columns = [column[0] for column in cursor.description]
        if not read_table:
            raise ToolError("sql_rejected", "Запрос должен опираться на агрегаты support_daily.")
        if len(columns) > MAX_COLUMNS or len(set(columns)) != len(columns) or any(
            not column or len(column) > 60 for column in columns
        ):
            raise ToolError("invalid_sql_result", "Нужно до восьми столбцов с короткими уникальными именами.")
        raw_rows = cursor.fetchmany(MAX_ROWS + 1)
        if len(raw_rows) > MAX_ROWS:
            raise ToolError("row_limit", "Уточните вопрос: результат содержит больше 25 строк.")
        for row in raw_rows:
            if any(isinstance(value, bytes) or (isinstance(value, str) and len(value) > 120)
                   or (isinstance(value, float) and not math.isfinite(value)) for value in row):
                raise ToolError("invalid_sql_result", "Результат содержит значение вне допустимого формата.")
        return {"rows": [dict(row) for row in raw_rows], "sources": ["support_tickets", "customers"]}
    except sqlite3.Error as error:
        if getattr(error, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT or perf_counter() >= deadline:
            raise ToolError("timeout", "SQL превысил лимит времени.") from error
        raise ToolError("sql_rejected", "SQLite отклонила запрос. Доступны агрегаты support_daily.") from error
