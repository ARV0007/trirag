"""A small work-order system (SQLite), standing in for a factory's maintenance software (CMMS).

The agent drafts a work order from its answer; a person approves it. Nothing is ever sent
anywhere automatically.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

DB = Path(__file__).resolve().parents[3] / "data" / "processed" / "work_orders.sqlite"


def _conn(db: Path | None = None) -> sqlite3.Connection:
    db = Path(db) if db else DB            # read the module setting at call time
    db.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(db)
    c.execute("""CREATE TABLE IF NOT EXISTS work_orders (
        id INTEGER PRIMARY KEY AUTOINCREMENT, created REAL, status TEXT, machine TEXT,
        fault TEXT, cause TEXT, steps TEXT, parts TEXT, priority TEXT, sources TEXT)""")
    return c


def create(machine: str, fault: str, cause: str, steps: list[str], parts: list[str],
           priority: str = "high", sources: list[str] | None = None, db: Path | None = None) -> dict:
    with _conn(db) as c:
        cur = c.execute("INSERT INTO work_orders (created,status,machine,fault,cause,steps,parts,priority,sources)"
                        " VALUES (?,?,?,?,?,?,?,?,?)",
                        (time.time(), "draft", machine, fault, cause, json.dumps(steps, ensure_ascii=False),
                         json.dumps(parts), priority, json.dumps(sources or [])))
        new_id = cur.lastrowid
    return get(new_id, db)            # read after the insert is committed


def get(order_id: int, db: Path | None = None) -> dict:
    with _conn(db) as c:
        c.row_factory = sqlite3.Row
        r = c.execute("SELECT * FROM work_orders WHERE id=?", (order_id,)).fetchone()
    if r is None:
        raise KeyError(order_id)
    d = dict(r)
    for k in ("steps", "parts", "sources"):
        d[k] = json.loads(d[k])
    return d


def list_all(db: Path | None = None) -> list[dict]:
    with _conn(db) as c:
        ids = [r[0] for r in c.execute("SELECT id FROM work_orders ORDER BY id DESC")]
    return [get(i, db) for i in ids]


def set_status(order_id: int, status: str, db: Path | None = None) -> dict:
    if status not in {"draft", "approved", "done", "cancelled"}:
        raise ValueError(status)
    with _conn(db) as c:
        c.execute("UPDATE work_orders SET status=? WHERE id=?", (status, order_id))
    return get(order_id, db)
