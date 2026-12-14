from trirag.memory import machines as M


def test_machine_notebook(tmp_path):
    db = tmp_path / "m.sqlite"
    M.register("pump_3", "Cooling water pump 3", "6205-2RS", 1797, db=db)
    M.log("pump_3", "greasing", {"grease": "SKF LGMT 2"}, t=100, db=db)
    M.log("pump_3", "diagnosis", {"label": "inner_race"}, t=200, db=db)
    M.log("pump_3", "greasing", {"grease": "SKF LGMT 2"}, t=300, db=db)

    assert len(M.history("pump_3", db=db)) == 3
    assert M.last("pump_3", "greasing", db=db)["t"] == 300
    assert M.last("pump_3", "repair", db=db) is None


def test_register_twice_updates(tmp_path):
    db = tmp_path / "m.sqlite"
    M.register("m1", "Motor 1", "6205", 1797, db=db)
    M.register("m1", "Motor 1 (rewound)", "6205", 1750, db=db)
    assert len(M.all_machines(db)) == 1 and M.get("m1", db)["rpm"] == 1750


def test_summary_counts_verified_repairs(tmp_path):
    db = tmp_path / "m.sqlite"
    M.register("m1", "Motor 1", db=db)
    M.log("m1", "greasing", {}, t=0, db=db)
    M.log("m1", "repair", {"cause": "c_misalignment", "verified": False}, t=10, db=db)
    M.log("m1", "repair", {"cause": "c_lubrication", "verified": True}, t=20, db=db)
    s = M.summary("m1", now=86400 * 30, db=db)
    assert s["days_since_greasing"] == 30.0
    assert s["past_confirmed_causes"] == ["c_lubrication"]
    assert s["past_failed_fixes"] == ["c_misalignment"]


def test_unknown_kind_rejected(tmp_path):
    import pytest
    with pytest.raises(ValueError):
        M.log("m1", "party", {}, db=tmp_path / "m.sqlite")
