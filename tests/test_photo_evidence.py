"""Vision output is validated: only labels from the action's list count as evidence."""

from trirag.agent import next_action as N
from trirag.intake import photo_evidence as P


def test_every_photo_action_has_a_look_for_each_outcome():
    for a in N.load_actions():
        if a.kind == "photo":
            assert set(P.LOOKS[a.id]) == set(a.likelihood), a.id


def test_prompt_lists_all_labels():
    prompt = P.build_prompt("act_damage_photo")
    assert all(f'"{k}"' in prompt for k in P.LOOKS["act_damage_photo"])


def test_parse_rejects_labels_off_the_list():
    assert P.parse({"outcome": "fluting", "confidence": 0.8}, "act_damage_photo")["outcome"] == "fluting"
    assert P.parse({"outcome": "c_current"}, "act_damage_photo")["outcome"] is None   # no cause names
    assert P.parse({"outcome": "unclear"}, "act_grease_photo")["outcome"] is None
