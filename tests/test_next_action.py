"""Smart next action: information per effort, outcomes, stopping."""

from trirag.agent import next_action as N
from trirag.agent import reasoning as R

BELIEF = R.normalise({"c_lubrication": 0.3, "c_contamination": 0.2, "c_misalignment": 0.2,
                      "c_overload": 0.15, "c_current": 0.1, "c_false_brinelling": 0.05})


def test_question_action_matches_day3_bayes():
    q = N.question_action("chk_vfd", "c_current", 0.95, 0.10)
    assert abs(N.info_gain(BELIEF, q) - (R.entropy(BELIEF) - R.expected_entropy(BELIEF, "c_current", (0.95, 0.10)))) < 1e-9
    after = N.update(BELIEF, q, "yes")
    assert after == R.update(BELIEF, "c_current", True, (0.95, 0.10))


def test_actions_file_is_a_proper_probability_model():
    for a in N.load_actions():
        for c in BELIEF:
            assert abs(sum(a.p(o, c) for o in a.likelihood) - 1) < 1e-3, (a.id, c)   # 4-decimal rounding


def test_chooses_by_gain_per_effort_and_respects_budget():
    acts = N.load_actions()
    a, gain = N.choose(BELIEF, acts, set(), spent=0.0)
    assert gain > 0 and a.cost <= N.EFFORT_BUDGET
    # with only 1.5 effort left, the raceway photo (4) and shaft voltage (3) are unaffordable
    a, _ = N.choose(BELIEF, acts, set(), spent=N.EFFORT_BUDGET - 1.5)
    assert a.cost <= 1.5


def test_unavailable_tool_is_skipped():
    acts = N.load_actions()
    first, _ = N.choose(BELIEF, acts, set(), 0.0)
    second, _ = N.choose(BELIEF, acts, set(), 0.0, unavailable={first.id})
    assert second.id != first.id


def test_stops_when_nothing_is_worth_it():
    sure = R.normalise({"c_lubrication": 0.999, "c_contamination": 0.001})
    assert N.choose(sure, N.load_actions(), set(), 0.0) is None


def test_read_outcome_and_decline():
    grease = next(a for a in N.load_actions() if a.id == "act_grease_photo")
    assert N.read_outcome(grease, "grease bilkul kaala aur dhool wala hai") == "dirty"
    temp = next(a for a in N.load_actions() if a.id == "act_temp")
    assert N.read_outcome(temp, "haan, 85 degree hai") == "hot"
    assert N.declined("IR gun nahi hai abhi")


def test_shaft_voltage_settles_the_current_question():
    v = next(a for a in N.load_actions() if a.id == "act_shaft_voltage")
    after = N.update(BELIEF, v, "high_voltage")
    assert max(after, key=after.get) == "c_current"


def test_damage_photo_trust_is_calibrated_from_measurements():
    import json
    a = json.loads(N.ACTIONS_FILE.read_text())
    photo = next(x for x in a["actions"] if x["id"] == "act_damage_photo")
    assert "calibration" in photo and photo["calibration"]["photos_per_cause"]
    # measured: fluting photos were recognised far less often than first guessed
    assert photo["likelihood"]["fluting"]["c_current"] < photo["likelihood_guess"]["fluting"]["c_current"]
