"""Safe, read-only, time-limited SQLite execution and result normalisation."""
from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

MAX_ROWS = 10000


@dataclass
class ExecResult:
    ok: bool
    rows: list | None
    error_type: str        # none | syntax | schema | timeout | forbidden | other
    error_msg: str = ""
    seconds: float = 0.0


_FORBIDDEN = re.compile(r"^\s*(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex)\b", re.I)


def classify_error(msg: str) -> str:
    m = msg.lower()
    if "no such table" in m or "no such column" in m or "ambiguous column" in m or "no such function" in m:
        return "schema"
    if "syntax" in m or "incomplete input" in m or "unrecognized token" in m:
        return "syntax"
    if "interrupted" in m:
        return "timeout"
    return "other"


def execute_sql(db_file: str | Path, sql: str, timeout_s: float = 10.0, max_rows: int = MAX_ROWS) -> ExecResult:
    sql = (sql or "").strip().rstrip(";")
    if not sql:
        return ExecResult(False, None, "syntax", "empty sql")
    if _FORBIDDEN.match(sql) or ";" in sql:
        return ExecResult(False, None, "forbidden", "only a single read-only statement is allowed")
    t0 = time.time()
    try:
        con = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True)
    except sqlite3.Error as e:
        return ExecResult(False, None, "other", str(e))
    deadline = t0 + timeout_s
    con.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 10000)
    try:
        cur = con.execute(sql)
        rows = cur.fetchmany(max_rows)
        return ExecResult(True, rows, "none", "", time.time() - t0)
    except sqlite3.Error as e:
        return ExecResult(False, None, classify_error(str(e)), str(e), time.time() - t0)
    except Exception as e:  # noqa
        return ExecResult(False, None, "other", repr(e), time.time() - t0)
    finally:
        con.close()


def _norm_val(v):
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, bytes):
        return v.hex()
    return v


def _row_key(r):
    return tuple((type(v).__name__ if v is None else "v", str(_norm_val(v))) for v in r)


def normalise_rows(rows: list, ordered: bool) -> tuple:
    keys = [_row_key(r) for r in rows]
    return tuple(keys) if ordered else tuple(sorted(keys))


def has_order_by(sql: str) -> bool:
    return bool(re.search(r"\border\s+by\b", sql or "", re.I))


def result_signature(res: ExecResult, ordered: bool = False):
    """Hashable signature of an execution result; None when execution failed."""
    if not res.ok or res.rows is None:
        return None
    rows = [tuple(sorted(_row_key(r))) for r in res.rows]   # column-order-insensitive
    return tuple(rows) if ordered else tuple(sorted(rows))


def results_match(pred: ExecResult, gold: ExecResult, gold_sql: str) -> bool:
    """Execution match. Order matters only if the gold query has ORDER BY.
    Column order is ignored by comparing row multisets after sorting values per row when unordered."""
    if not pred.ok or not gold.ok:
        return False
    ordered = has_order_by(gold_sql)
    p = [tuple(sorted(_row_key(r))) for r in pred.rows] if not ordered else [_row_key(r) for r in pred.rows]
    g = [tuple(sorted(_row_key(r))) for r in gold.rows] if not ordered else [_row_key(r) for r in gold.rows]
    if len(p) != len(g):
        return False
    if ordered:
        # per-row column-order-insensitive but row order must match
        p = [tuple(sorted(x)) for x in p]
        g = [tuple(sorted(x)) for x in g]
        return p == g
    return sorted(p) == sorted(g)
