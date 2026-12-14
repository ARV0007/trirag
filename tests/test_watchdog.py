"""Watchdog: trend fitting, remaining life, acting on a degrading machine, staying quiet otherwise."""

import numpy as np

from trirag.actions import work_orders
from trirag.memory import machines as M
from trirag.vibration.bearings import lookup_bearing
from trirag.watchdog import simulate as S
from trirag.watchdog import trend as T
from trirag.watchdog import watchdog as W


def readings(values, fault="outer_race"):
    return [{"day": d, "scores": {fault: v, "inner_race": 0.4, "ball": 0.4}} for d, v in values]


def test_flat_healthy_trend():
    tr = T.fit(readings([(d, 0.5) for d in range(10)]))
    assert tr.status == "healthy" and tr.rul_days is None


def test_rising_trend_gives_remaining_life_with_a_range():
    tr = T.fit(readings([(d, 1.0 + 0.05 * d) for d in range(10)]))   # score 1.45 today, +0.05/day
    assert tr.status == "degrading"
    assert abs(tr.rul_days - (T.ALARM - 1.45) / 0.05) < 0.5
    assert tr.rul_low <= tr.rul_days <= tr.rul_high


def test_alarm_status():
    assert T.fit(readings([(d, 2.7 + 0.01 * d) for d in range(6)])).status == "alarm"


def test_simulated_defect_raises_the_score():
    b = lookup_bearing("6205")
    f = b.defect_frequencies(1797)
    rng = np.random.default_rng(0)
    from trirag.agent.learning import severity
    quiet = severity(rng.standard_normal(24000), 12000, 1797, b)["scores"]["outer_race"]
    loud = severity(rng.standard_normal(24000) + S.defect_signal(12000, 2, f["BPFO"], 4.0, rng),
                    12000, 1797, b)["scores"]["outer_race"]
    assert loud > T.DETECT > quiet


def test_watchdog_drafts_one_work_order_for_a_degrading_machine(tmp_path):
    db, wo = tmp_path / "m.sqlite", tmp_path / "wo.sqlite"
    M.register("pump_7", "Pump 7", "6205", 1797, db=db)
    for d in range(12):
        M.log("pump_7", "reading", {"label": "outer_race" if d > 6 else "normal",
                                    "scores": {"outer_race": 1.0 + 0.12 * d, "inner_race": 0.4, "ball": 0.4}},
              t=d * W.DAY, db=db)
    rep = W.check_machine("pump_7", now=11 * W.DAY, db=db, wo_db=wo)
    assert rep["trend"]["status"] in ("degrading", "alarm") and rep["work_order"] is not None
    assert rep["work_order"]["status"] == "draft"                 # a person approves it
    again = W.check_machine("pump_7", now=11 * W.DAY, db=db, wo_db=wo)
    assert again["work_order"] is None and "already" in again["decisions"][0]
    assert len(work_orders.list_all(wo)) == 1


def test_watchdog_stays_quiet_on_a_healthy_machine(tmp_path):
    db, wo = tmp_path / "m.sqlite", tmp_path / "wo.sqlite"
    M.register("fan_1", "Fan 1", db=db)
    for d in range(10):
        M.log("fan_1", "reading", {"label": "normal", "scores": {"outer_race": 0.5, "inner_race": 0.4, "ball": 0.4}},
              t=d * W.DAY, db=db)
    rep = W.check_machine("fan_1", now=9 * W.DAY, db=db, wo_db=wo)
    assert rep["work_order"] is None and rep["trend"]["status"] == "healthy"


def test_watchdog_runs_the_closed_loop_review(tmp_path):
    from trirag.agent import learning as L
    db, wo = tmp_path / "m.sqlite", tmp_path / "wo.sqlite"
    M.register("m1", "Motor 1", db=db)
    cid = L.open_case("m1", "inner_race", {"c_lubrication": 0.6, "c_contamination": 0.4}, t=0, db=db)
    L.record_repair(cid, "c_lubrication", check={"defect_gone": True, "fault_share": 0}, t=W.DAY, db=db)
    rep = W.check_machine("m1", now=(2 + L.RECUR_DAYS) * W.DAY, db=db, wo_db=wo)
    assert any("repair confirmed: c_lubrication" in d for d in rep["decisions"])
