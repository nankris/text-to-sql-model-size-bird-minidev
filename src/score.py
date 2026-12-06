"""Strict EX scorer: same rule as bird-bench/mini_dev evaluation_ex.py at commit
1c49a375e76c471e218564da3f4617513d33e371 (set of result rows equal), re-implemented on sqlite3
with a wall clock timeout (120 s, official default is 30 s). Reference copy in src/vendor/. CPU only."""
import sqlite3, threading
from pathlib import Path


def run(db: Path, sql: str, timeout: float = 120.0):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    timer = threading.Timer(timeout, con.interrupt)
    timer.start()
    try:
        return con.execute(sql).fetchall()
    finally:
        timer.cancel(); con.close()


def ex(db: Path, pred_sql: str, gold_sql: str, timeout: float = 120.0):
    """Returns (correct:int, status) status in ok, pred_error, empty_pred, gold_error."""
    if not pred_sql.strip():
        return 0, "empty_pred"
    try:
        g = run(db, gold_sql, timeout)
    except Exception:
        return 0, "gold_error"
    try:
        p = run(db, pred_sql, timeout)
    except Exception:
        return 0, "pred_error"
    return int(set(p) == set(g)), "ok"
