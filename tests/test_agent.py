"""Agent tests with fake tools: no Neo4j, Qdrant, models or LLM needed."""

from types import SimpleNamespace

import numpy as np
import pytest

import mistri.agent.graph as G
from mistri.agent import reasoning as R
from mistri.agent.lang import detect_language
from mistri.graph.query import explain_failure_offline


class FakeSearcher:
    def search(self, question, k=5, mode="hybrid", extra_queries=None):
        return [SimpleNamespace(doc_id="skf_bearing_damage", pages=[64], headings=[],
                                text="Inadequate lubricant film leads to surface distress.", score=1.0)]


def fake_verdict(label):
    def fn(signal, fs, rpm, bearing):
        phys = SimpleNamespace(explain=lambda: f"{label} evidence", defect_frequencies={"BPFI": 162.2})
        return SimpleNamespace(label=label, certainty="strong", physics=phys, ml_probs={label: 0.9},
                               summary=lambda: label)
    return fn


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    monkeypatch.setattr(G, "rewrite_query", lambda t: "bearing noise and heat")
    monkeypatch.setattr(G, "compose", lambda q, lang, facts, sources: {
        "answer": f"[{lang}] " + facts.get("summary", "manual answer"),
        "citations_kept": 1, "citations_removed": 0})


def session(label="inner_race"):
    from mistri.vibration.bearings import lookup_bearing
    tools = G.Tools(searcher=FakeSearcher(), explain_failure=explain_failure_offline,
                    verdict_fn=fake_verdict(label), bearing_lookup=lookup_bearing)
    return G.MistriSession(tools)


def test_language_detection():
    assert detect_language("मोटर से आवाज़ आ रही है") == "hi"
    assert detect_language("motor se awaaz aa rahi hai") == "hinglish"
    assert detect_language("The motor is noisy") == "en"


def test_information_gain_prefers_the_question_that_splits_belief():
    belief = {"a": 0.45, "b": 0.45, "c": 0.10}
    checks = {"ka": "a", "kb": "b", "kc": "c"}
    assert R.best_check(belief, checks, set()) in {"ka", "kb"}
    assert R.best_check(belief, checks, {"ka", "kb", "kc"}) is None


def test_bayes_update_moves_belief_the_right_way():
    b = {"a": 0.5, "b": 0.5}
    assert R.update(b, "a", True)["a"] == pytest.approx(0.8)
    assert R.update(b, "a", False)["a"] == pytest.approx(0.2)


@pytest.mark.parametrize("text,expected", [("haan", True), ("nahi", False), ("हाँ", True),
                                           ("नहीं", False), ("yes it is", True), ("hmm", None)])
def test_reply_classifier(text, expected):
    assert R.classify_reply(text, "chk_vfd") is expected


def test_greasing_reply_semantics():
    assert R.classify_reply("6 mahine se nahi hui", "chk_greasing") is True
    assert R.classify_reply("last week kiya tha", "chk_greasing") is False


def test_full_conversation_asks_then_answers_in_hinglish():
    s = session()
    first = s.start("motor se ghar ghar awaaz aa rahi hai", signal=np.zeros(12000))
    assert first["type"] == "question"
    assert s.state["lang"] == "hinglish"
    asked = s.state["pending_check"]
    # technician confirms the cause behind the first question
    out = s.reply("haan")
    for _ in range(3):
        if out["type"] == "answer":
            break
        out = s.reply("nahi")
    assert out["type"] == "answer"
    top = max(s.state["belief"], key=s.state["belief"].get)
    assert s.state["checks"][asked] == top            # the confirmed cause wins
    assert out["answer"].startswith("[hinglish]")


def test_text_only_non_bearing_question_answers_from_manuals():
    s = session()
    out = s.start("The pump gives no water after starting")
    assert out["type"] == "answer" and not s.state["belief"]


def test_volunteered_fact_is_used_and_unrelated_no_is_ignored():
    ev = R.interpret_reply("6 mahine se greasing nahi hui", "chk_alignment")
    assert ev == {"chk_greasing": True}          # the real clue, not "no misalignment"


def test_dont_know_is_no_evidence():
    assert R.interpret_reply("pata nahi", "chk_seal_dust") == {}
    assert R.interpret_reply("पता नहीं", "chk_vfd") == {}


def test_multi_page_citations_are_checked_page_by_page():
    from mistri.agent.compose import check_citations
    text, kept, removed = check_citations("Prime it [crane p.1, p.9] and [skf p.4]",
                                          {("crane", 1)})
    assert text == "Prime it [crane p.1] and " and kept == 1 and removed == 2
