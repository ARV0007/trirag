"""Closed loop: repair -> check -> reopen or confirm -> learned priors."""

from trirag.agent import learning as L
from trirag.memory import machines as M

DAY = 86400
BASE = {"c_lubrication": 0.3, "c_contamination": 0.2, "c_misalignment": 0.2,
        "c_overload": 0.15, "c_current": 0.1, "c_false_brinelling": 0.05}


def test_learned_priors_follow_the_plant():
    assert L.learned_priors(BASE, []) == L.R.normalise(BASE)          # no data: textbook
    dusty = [{"machine_id": "m", "fault": "inner_race", "cause": "c_contamination"}] * 30
    p = L.learned_priors(BASE, dusty)
    assert max(p, key=p.get) == "c_contamination"


def test_same_machine_counts_more():
    one = [{"machine_id": "m1", "fault": "x", "cause": "c_current"}]
    assert L.learned_priors(BASE, one, "m1")["c_current"] > L.learned_priors(BASE, one, "m2")["c_current"]


def test_reopen_moves_belief_off_the_failed_cause():
    b = L.reopen(L.R.normalise(BASE), "c_lubrication")
    assert max(b, key=b.get) != "c_lubrication"
    assert L.next_cause(b, ["c_lubrication"]) in ("c_contamination", "c_misalignment")


def test_case_confirmed_after_quiet_period(tmp_path):
    db = tmp_path / "m.sqlite"
    M.register("m1", "Motor 1", db=db)
    cid = L.open_case("m1", "inner_race", L.R.normalise(BASE), t=0, db=db)
    r = L.record_repair(cid, "c_lubrication", check={"defect_gone": True, "fault_share": 0.0},
                        t=1 * DAY, db=db)
    assert r["status"] == "watching"
    assert L.review_outcomes("m1", now=30 * DAY, db=db) == []          # too early to say
    done = L.review_outcomes("m1", now=(1 + L.RECUR_DAYS) * DAY, db=db)
    assert done[0]["status"] == "closed" and done[0]["confirmed_cause"] == "c_lubrication"
    assert L.outcomes("inner_race", db=db)[0]["cause"] == "c_lubrication"


def test_recurrence_reopens_with_next_cause(tmp_path):
    db = tmp_path / "m.sqlite"
    M.register("m1", "Motor 1", db=db)
    cid = L.open_case("m1", "inner_race", L.R.normalise(BASE), t=0, db=db)
    L.record_repair(cid, "c_lubrication", check={"defect_gone": True, "fault_share": 0.0}, t=DAY, db=db)
    M.log("m1", "reading", {"label": "inner_race"}, t=40 * DAY, db=db)   # it came back
    r = L.review_outcomes("m1", now=41 * DAY, db=db)[0]
    assert r["status"] == "reopened" and r["failed_cause"] == "c_lubrication"
    assert r["next_cause"] != "c_lubrication"
    assert L.outcomes(db=db) == []                                      # failures teach nothing positive
    assert any(c["case_id"] == cid for c in L.open_cases(db))


def test_defect_still_there_reopens_at_once(tmp_path):
    db = tmp_path / "m.sqlite"
    M.register("m1", "Motor 1", db=db)
    cid = L.open_case("m1", "outer_race", L.R.normalise(BASE), t=0, db=db)
    r = L.record_repair(cid, "c_lubrication", check={"defect_gone": False, "fault_share": 0.8}, t=DAY, db=db)
    assert r["status"] == "reopened" and "still present" in r["reason"]


def test_after_repair_check_on_a_healthy_signal():
    import numpy as np

    from trirag.vibration.bearings import lookup_bearing
    rng = np.random.default_rng(0)
    healthy = rng.standard_normal(12000 * 3)
    r = L.after_repair_check("inner_race", healthy, 12000, 1797, lookup_bearing("6205"))
    assert r["defect_gone"] and r["after"]["windows"] == 3
