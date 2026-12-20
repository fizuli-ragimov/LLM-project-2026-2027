from __future__ import annotations

import csv
import json
import math
import re
import sqlite3
from pathlib import Path
from time import perf_counter

CORPUS = Path(__file__).resolve().parents[1] / "corpus" / "tables"
DATA_START, DATA_END = "2024-10-01", "2026-09-30"
ROW_LIMIT, RESULT_BYTES, SQL_LENGTH = 100, 64_000, 12_000
SQL_TIMEOUT_SECONDS = 1.0

TABLES = ("customers", "subscriptions", "payments", "support_tickets")
VIEWS = f"""
CREATE VIEW revenue_allocations AS
WITH RECURSIVE offsets(n) AS (
    SELECT 0 UNION ALL SELECT n+1 FROM offsets WHERE n < 11
), allocations AS (
    SELECT p.payment_id, s.subscription_id, s.customer_id, s.plan, c.segment, c.region,
        date(p.billing_period_start, 'start of month', printf('+%d months', n),
            printf('+%d days', MIN(
                CAST(strftime('%d', p.billing_period_start) AS INTEGER),
                CAST(strftime('%d', date(p.billing_period_start, 'start of month',
                    printf('+%d months', n+1), '-1 day')) AS INTEGER)
            ) - 1)) AS allocation_date,
        CASE p.operation_type WHEN 'refund' THEN -p.amount_rub ELSE p.amount_rub END
            / CASE s.billing_cycle WHEN 'annual' THEN 12.0 ELSE 1 END AS recognized_amount_rub
    FROM payments p JOIN subscriptions s USING (subscription_id)
    JOIN customers c USING (customer_id)
    CROSS JOIN offsets
    WHERE p.status = 'succeeded' AND (s.billing_cycle = 'annual' OR n = 0)
)
SELECT * FROM allocations WHERE allocation_date BETWEEN '{DATA_START}' AND '{DATA_END}';

CREATE VIEW first_successful_payments AS
SELECT s.customer_id, MIN(p.paid_at) AS first_paid_at
FROM payments p JOIN subscriptions s USING (subscription_id)
WHERE p.operation_type = 'charge' AND p.status = 'succeeded'
GROUP BY s.customer_id;
"""
SOURCES = frozenset(TABLES) | {"revenue_allocations", "first_successful_payments"}
SAFE_FUNCTIONS = {
    "abs", "avg", "cast", "ceil", "ceiling", "coalesce", "count", "date", "datetime",
    "dense_rank", "first_value", "floor", "glob", "group_concat", "ifnull", "iif",
    "instr", "julianday", "lag", "last_value", "lead", "length", "like", "lower",
    "ltrim", "max", "min", "nullif", "nth_value", "ntile", "percent_rank", "printf",
    "rank", "replace", "round", "row_number", "rtrim", "strftime", "substr",
    "substring", "sum", "time", "total", "trim", "typeof", "unixepoch", "upper",
}


class QueryRejected(ValueError):
    def __init__(self, code: str, message: str, *, repairable: bool = False):
        super().__init__(message)
        self.code = code
        self.repairable = repairable


class AnalyticsDatabase:
    def __init__(self, corpus: Path = CORPUS):
        if not hasattr(sqlite3.Connection, "setlimit"):
            raise RuntimeError("The new SQL sandbox requires Python 3.11 or newer.")
        self._db = sqlite3.connect(":memory:", cached_statements=0)
        self._sources: set[str] = set()
        self._denied = False
        try:
            self._db.execute("PRAGMA foreign_keys = ON")
            self._db.executescript((CORPUS.parent / "schema.sql").read_text(encoding="utf-8"))
            for table in TABLES:
                columns = [row[1] for row in self._db.execute(f"PRAGMA table_info({table})")]
                with (corpus / f"{table}.csv").open(encoding="utf-8", newline="") as stream:
                    reader = csv.DictReader(stream)
                    if set(columns) != set(reader.fieldnames or []):
                        raise ValueError(f"CSV schema does not match {table}")
                    self._db.executemany(
                        f"INSERT INTO {table} VALUES ({','.join('?' for _ in columns)})",
                        ([row[column] or None for column in columns] for row in reader),
                    )
            self._db.executescript(VIEWS)
            self._db.commit()
            self._schema = {
                name: sql for name, sql in self._db.execute(
                    "SELECT name, sql FROM sqlite_master WHERE type IN ('table', 'view') ORDER BY name"
                ) if name in SOURCES
            }
            self._db.execute("PRAGMA query_only = ON")
            self._db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, RESULT_BYTES)
            self._db.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, SQL_LENGTH)
            self._db.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 100)
            self._db.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, 64)
            self._db.set_authorizer(self._authorize)
        except Exception:
            self._db.close()
            raise

    def _authorize(self, action, first, second, database, trigger):
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ:
            if database in ("main", None) and first in SOURCES:
                self._sources.add(first)
                return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION and (second or "").lower() in SAFE_FUNCTIONS:
            return sqlite3.SQLITE_OK
        self._denied = True
        return sqlite3.SQLITE_DENY

    def schema(self) -> dict:
        return self._schema

    def query(self, sql: str, parameters: list | tuple = (), *, timeout=None) -> dict:
        if not isinstance(sql, str) or not re.match(r"^\s*(SELECT|WITH)\b", sql, re.IGNORECASE):
            raise QueryRejected("forbidden_statement", "Only one SELECT or WITH query is allowed.")
        if not isinstance(parameters, (list, tuple)):
            raise QueryRejected("invalid_parameters", "Expected positional parameters.", repairable=True)
        if len(sql.encode("utf-8")) > SQL_LENGTH or len(parameters) > 100:
            raise QueryRejected("input_limit", "SQL or parameter limit exceeded.")
        for value in parameters:
            if type(value) not in (str, int, float, type(None)):
                raise QueryRejected("invalid_parameters", "Invalid parameter type.", repairable=True)
            if type(value) is float and not math.isfinite(value):
                raise QueryRejected("invalid_parameters", "Non-finite number.", repairable=True)
            if type(value) is int and not -(2**63) <= value < 2**63:
                raise QueryRejected("invalid_parameters", "Integer outside SQLite range.", repairable=True)
            if isinstance(value, str) and len(value.encode("utf-8")) > RESULT_BYTES:
                raise QueryRejected("input_limit", "Parameter length limit exceeded.")
        self._sources.clear()
        self._denied = False
        started = perf_counter()
        limit = SQL_TIMEOUT_SECONDS if timeout is None else min(SQL_TIMEOUT_SECONDS, timeout)
        self._db.set_progress_handler(lambda: int(perf_counter() - started > limit), 1000)
        try:
            cursor = self._db.execute(sql, tuple(parameters))
            columns = [column[0] for column in cursor.description]
            if len({column.casefold() for column in columns}) != len(columns):
                raise QueryRejected("duplicate_columns", "Use distinct aliases for result columns.", repairable=True)
            if not self._sources:
                raise QueryRejected("missing_source", "Query must read an approved source.", repairable=True)
            values = cursor.fetchmany(ROW_LIMIT + 1)
            if len(values) > ROW_LIMIT:
                raise QueryRejected("row_limit", f"Result exceeds {ROW_LIMIT} rows.")
            result = {
                "columns": columns, "rows": [dict(zip(columns, row)) for row in values],
                "sources": sorted(self._sources), "row_count": len(values),
            }
            if len(json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8")) > RESULT_BYTES:
                raise QueryRejected("result_limit", "Result exceeds the maximum permitted size.")
            return result
        except sqlite3.Error as error:
            code = getattr(error, "sqlite_errorcode", None)
            if self._denied or code == sqlite3.SQLITE_AUTH:
                raise QueryRejected("access_denied", "SQL violates the read-only policy.") from error
            if code == sqlite3.SQLITE_INTERRUPT:
                raise QueryRejected("timeout", "SQL execution deadline exceeded.") from error
            if isinstance(error, sqlite3.ProgrammingError) and "one statement" in str(error):
                raise QueryRejected("forbidden_statement", "Multiple statements are forbidden.") from error
            if code == sqlite3.SQLITE_ERROR or isinstance(error, sqlite3.ProgrammingError):
                raise QueryRejected("invalid_sql", str(error)[:300], repairable=True) from error
            raise QueryRejected("sql_error", "SQL execution failed.") from error
        except QueryRejected:
            raise
        except (OverflowError, TypeError, ValueError) as error:
            raise QueryRejected("invalid_result", "SQL returned a value that cannot be represented.") from error
        finally:
            self._db.set_progress_handler(None, 0)

    def close(self):
        self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
