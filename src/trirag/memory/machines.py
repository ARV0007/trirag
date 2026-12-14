"""Machine memory: one notebook page per machine (SQLite).

A senior mechanic remembers "this pump was greased in March, its bearing was changed last year,
and its vibration has been creeping up for weeks". TriRAG keeps the same notebook:

  machines  what the machine is (name, bearing, speed)
  events    everything that happens to it, in time order:
              diagnosis  a vibration verdict + the cause TriRAG believed
              repair     a fix that was tried, and whether the re-check confirmed it worked
              greasing   relubrication (date, grease)
              reading    a routine vibration reading (fault severity per fault type)
              note       anything else a technician says

One events table (not one table per kind) gives the watchdog a single timeline for free.
The `data` column is JSON, so each kind carries its own details without schema changes.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

DB = Path(__file__).resolve().parents[3] / "data" / "processed" / "machines.sqlite"
KINDS = {"diagnosis", "repair", "greasing", "reading", "note"}


def path(db: Path | None = None) -> Path:
    """The database file: an explicit path, else the module setting (read at call time)."""
    return Path(db) if db else DB


def _conn(db: Path | None = None) -> sqlite3.Connection:
    db = path(db)
    db.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(db)
    c.execute("""CREATE TABLE IF NOT EXISTS machines (
        id TEXT PRIMARY KEY, name TEXT, kind TEXT, bearing TEXT, rpm REAL, created REAL)""")
    c.execute("""CREATE TABLE IF NOT EXISTS events (
        id INTEGER PRIMARY KEY AUTOINCREMENT, machine_id TEXT, t REAL, kind TEXT, data TEXT)""")
    c.execute("CREATE INDEX IF NOT EXISTS ev_machine ON events(machine_id, kind, t)")
    return c


def register(machine_id: str, name: str, bearing: str = "6205", rpm: float = 1797.0,
             kind: str = "induction_motor", db: Path | None = None) -> dict:
    """Add a machine, or update it if it already exists."""
    with _conn(db) as c:
        c.execute("INSERT INTO machines VALUES (?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
                  "name=excluded.name, kind=excluded.kind, bearing=excluded.bearing, rpm=excluded.rpm",
                  (machine_id, name, kind, bearing, rpm, time.time()))
    return get(machine_id, db)


def get(machine_id: str, db: Path | None = None) -> dict | None:
    with _conn(db) as c:
        r = c.execute("SELECT id, name, kind, bearing, rpm, created FROM machines WHERE id=?",
                      (machine_id,)).fetchone()
    return None if r is None else dict(zip(("id", "name", "kind", "bearing", "rpm", "created"), r))


def all_machines(db: Path | None = None) -> list[dict]:
    with _conn(db) as c:
        ids = [r[0] for r in c.execute("SELECT id FROM machines ORDER BY id")]
    return [get(i, db) for i in ids]


def log(machine_id: str, kind: str, data: dict, t: float | None = None, db: Path | None = None) -> int:
    """Write one event into the machine's notebook. Returns the event id."""
    if kind not in KINDS:
        raise ValueError(f"unknown event kind: {kind}")
    with _conn(db) as c:
        cur = c.execute("INSERT INTO events (machine_id, t, kind, data) VALUES (?,?,?,?)",
                        (machine_id, time.time() if t is None else t, kind,
                         json.dumps(data, ensure_ascii=False)))
        return cur.lastrowid


def history(machine_id: str | None = None, kind: str | None = None, db: Path | None = None) -> list[dict]:
    """Events oldest first. machine_id=None means all machines (used for learning)."""
    sql, args = "SELECT id, machine_id, t, kind, data FROM events WHERE 1=1", []
    if machine_id:
        sql += " AND machine_id=?"
        args.append(machine_id)
    if kind:
        sql += " AND kind=?"
        args.append(kind)
    with _conn(db) as c:
        rows = c.execute(sql + " ORDER BY t, id", args).fetchall()
    return [{"id": i, "machine_id": m, "t": t, "kind": k, "data": json.loads(d)} for i, m, t, k, d in rows]


def last(machine_id: str, kind: str, db: Path | None = None) -> dict | None:
    """The most recent event of one kind, or None."""
    events = history(machine_id, kind, db)
    return events[-1] if events else None


def summary(machine_id: str, now: float | None = None, db: Path | None = None) -> dict:
    """What the agent should know before talking about this machine (fed into its reasoning)."""
    now = time.time() if now is None else now
    m = get(machine_id, db)
    if m is None:
        return {}
    greased = last(machine_id, "greasing", db)
    repairs = history(machine_id, "repair", db)
    diags = history(machine_id, "diagnosis", db)
    return {
        "machine": m,
        "days_since_greasing": None if greased is None else round((now - greased["t"]) / 86400, 1),
        "past_confirmed_causes": [r["data"]["cause"] for r in repairs if r["data"].get("verified")],
        "past_failed_fixes": [r["data"]["cause"] for r in repairs if r["data"].get("verified") is False],
        "diagnoses": len(diags),
        "last_diagnosis": diags[-1]["data"] if diags else None,
    }
