"""The Mistri agent as a LangGraph state machine.

                 first turn                              follow-up turn
   START -> intake -> diagnose -> plan -> retrieve ->     START -> absorb ----+
                                                   \\                         |
                                                    +-> decide <-------------+
                                                         |       |
                                                       ask     answer -> END
                                                         |
                                                        END (wait for the technician)

  intake    language, English search query
  diagnose  vibration verdict (physics first, ML second opinion) if a signal was given
  plan      fault graph: possible causes + starting belief + one check question per cause
  retrieve  hybrid search over the manuals (original text + English rewrite)
  absorb    read the technician's reply to the last question, update the belief (Bayes)
  decide    ask the most informative question, or answer when sure / out of questions
  answer    LLM writes the reply in the technician's language; citations are verified

The state is a plain dict so a session can be stored between turns (API, CLI, tests).
"""

from __future__ import annotations

import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from mistri.agent import reasoning as R
from mistri.agent.compose import compose
from mistri.agent.lang import detect_language, rewrite_query

MAX_QUESTIONS = 3
CONFIDENCE_BAR = 0.6
BEARING_WORDS = r"(bearing|बेयरिंग|ghar|grind|rumbl|vibrat|कंपन|आवाज़|awaaz|noise|garam|गरम|hot)"


class State(TypedDict, total=False):
    question: str
    lang: str
    query_en: str
    signal: Any                 # numpy array (not persisted)
    fs: int
    rpm: float
    bearing: str
    machine: str
    verdict: dict
    causes: dict                # cause_id -> row from the graph
    checks: dict                # check_id -> cause_id
    likes: dict                 # check_id -> (tp, fp) reliability of that question
    belief: dict
    asked: list
    pending_check: str | None
    reply: str
    sources: list
    status: str                 # "asking" | "answered"
    answer: dict
    trace: list                 # what happened, step by step (shown in the UI)


def spectrum_for_ui(s: State, v) -> dict:
    """Envelope spectrum of the first second (0-500 Hz) + defect lines, for the UI chart."""
    try:
        from mistri.vibration.envelope import envelope_spectrum
        fs = s.get("fs", 12000)
        spec = envelope_spectrum(s["signal"][:fs], fs, max_freq=500)
        return {"freqs": [round(float(f), 1) for f in spec.freqs],
                "amps": [round(float(a), 6) for a in spec.amps],
                "lines": v.physics.defect_frequencies}
    except Exception:  # noqa: BLE001 - UI extra, never break the diagnosis
        return {}


class Tools:
    """Everything the agent touches in the outside world, injectable for tests."""

    def __init__(self, searcher=None, explain_failure=None, verdict_fn=None, bearing_lookup=None):
        if searcher is None:
            from mistri.retrieval.search import HybridSearcher
            searcher = HybridSearcher()
        if explain_failure is None:
            from mistri.graph.query import explain_failure
        if verdict_fn is None:
            from mistri.vibration.model import verdict as verdict_fn
        if bearing_lookup is None:
            from mistri.vibration.bearings import lookup_bearing as bearing_lookup
        self.searcher, self.explain_failure = searcher, explain_failure
        self.verdict, self.lookup_bearing = verdict_fn, bearing_lookup


def build_agent(tools: Tools):
    def intake(s: State) -> State:
        lang = detect_language(s["question"])
        q_en = s["question"] if lang == "en" else rewrite_query(s["question"])
        return {"lang": lang, "query_en": q_en, "asked": [], "trace": [f"language={lang}; query_en={q_en!r}"]}

    def diagnose(s: State) -> State:
        if s.get("signal") is None:
            return {"verdict": {}, "trace": s["trace"] + ["no vibration data: text-only mode"]}
        bearing = tools.lookup_bearing(s.get("bearing") or "6205")
        if bearing is None:
            return {"verdict": {}, "trace": s["trace"] + [
                f"bearing {s.get('bearing')!r} not in the catalogue: cannot compute defect "
                "frequencies, so no vibration diagnosis (no guessing)"]}
        v = tools.verdict(s["signal"], s.get("fs", 12000), s.get("rpm", 1797.0), bearing)
        vd = {"label": v.label, "certainty": v.certainty, "explain": v.physics.explain(),
              "defect_frequencies": v.physics.defect_frequencies, "ml_probs": v.ml_probs,
              "bearing": bearing.name, "spectrum": spectrum_for_ui(s, v)}
        return {"verdict": vd, "trace": s["trace"] + [f"vibration verdict: {v.summary()}"]}

    def plan(s: State) -> State:
        label = s["verdict"].get("label")
        bearing_talk = re.search(BEARING_WORDS, s["question"].lower())
        if label and label != "normal":
            labels = [label]
        elif not s["verdict"] and bearing_talk:
            labels = ["inner_race", "outer_race", "ball"]     # bearing complaint, no signal
        else:
            return {"causes": {}, "checks": {}, "belief": {}, "likes": {},
                    "trace": s["trace"] + ["no bearing fault to reason about: answer from manuals"]}
        causes: dict[str, dict] = {}
        prior: dict[str, float] = {}
        for lab in labels:
            for row in tools.explain_failure(lab):
                causes.setdefault(row["cause_id"], row)
                prior[row["cause_id"]] = prior.get(row["cause_id"], 0.0) + (row["prior"] or 0.1)
        belief = R.normalise(prior)
        checks = {row["check_id"]: cid for cid, row in causes.items() if row.get("check_id")}
        likes = {row["check_id"]: (row.get("tp") or 0.8, row.get("fp") or 0.2)
                 for row in causes.values() if row.get("check_id")}
        return {"causes": causes, "checks": checks, "belief": belief, "likes": likes,
                "trace": s["trace"] + [f"graph: {len(causes)} candidate causes, entropy {R.entropy(belief):.2f} bits"]}

    def retrieve(s: State) -> State:
        hits = tools.searcher.search(s["question"], k=5, mode="hybrid", extra_queries=[s["query_en"]])
        sources = [{"doc_id": h.doc_id, "pages": h.pages, "text": h.text} for h in hits]
        return {"sources": sources,
                "trace": s["trace"] + ["retrieved: " + ", ".join(f"{h.doc_id} p{h.pages}" for h in hits)]}

    def absorb(s: State) -> State:
        k = s["pending_check"]
        evidence = R.interpret_reply(s["reply"], k)
        belief, asked, notes = s["belief"], list(s["asked"]), []
        for check, positive in evidence.items():
            if check not in s["checks"]:
                continue
            belief = R.update(belief, s["checks"][check], positive, s["likes"].get(check, R.DEFAULT_LIKE))
            notes.append(f"{'points to' if positive else 'points away from'} {s['checks'][check]}"
                         + ("" if check == k else " (volunteered)"))
            if check not in asked:
                asked.append(check)                  # answered already: do not ask it again
        if not evidence:
            notes.append(f"unclear about {s['checks'][k]}")
        return {"belief": belief, "pending_check": None, "asked": asked,
                "trace": s["trace"] + [f"reply {s['reply']!r}: " + "; ".join(notes) +
                                       f"; top cause now {max(belief, key=belief.get)} {max(belief.values()):.0%}"]}

    def decide(s: State) -> State:
        return {}

    def route(s: State) -> str:
        if not s.get("belief"):
            return "answer"
        if R.confident(s["belief"], CONFIDENCE_BAR) or len(s["asked"]) >= MAX_QUESTIONS:
            return "answer"
        return "ask" if R.best_check(s["belief"], s["checks"], set(s["asked"]), s["likes"]) else "answer"

    def ask(s: State) -> State:
        k = R.best_check(s["belief"], s["checks"], set(s["asked"]), s["likes"])
        row = s["causes"][s["checks"][k]]
        text = {"hi": row.get("question_hi"), "hinglish": row.get("question_hinglish")}.get(
            s["lang"]) or row["question"]
        return {"pending_check": k, "asked": s["asked"] + [k], "status": "asking",
                "answer": {"answer": text, "type": "question"},
                "trace": s["trace"] + [f"ask {k} (highest information gain)"]}

    def answer(s: State) -> State:
        facts: dict[str, Any] = {}
        sources = list(s.get("sources", []))
        if s.get("verdict"):
            facts["vibration_diagnosis"] = s["verdict"]
        if s.get("belief"):
            ranked = sorted(s["belief"].items(), key=lambda kv: -kv[1])[:3]
            facts["likely_causes"] = []
            for cid, p in ranked:
                row = s["causes"][cid]
                facts["likely_causes"].append({"cause": row["cause"], "probability": round(p, 2),
                                               "fix": row["fix"], "source": f"[{row['doc_id']} p.{row['pages'][0]}]"})
                sources.append({"doc_id": row["doc_id"], "pages": row["pages"],
                                "text": f"{row['cause']}. Fix: {row['fix']}"})
            facts["questions_asked"] = len(s["asked"])
            facts["summary"] = f"Most likely cause: {s['causes'][ranked[0][0]]['cause']} ({ranked[0][1]:.0%})."
        out = compose(s["question"], s["lang"], facts, sources)
        out["type"] = "answer"
        if s.get("belief") and s.get("verdict", {}).get("label") not in (None, "normal"):
            top = s["causes"][max(s["belief"], key=s["belief"].get)]
            bearing = s["verdict"].get("bearing", "")
            out["work_order_draft"] = {
                "machine": s.get("machine", "induction_motor"),
                "fault": s["verdict"]["label"], "cause": top["cause"],
                "steps": [top["fix"]], "parts": [bearing.split(" JEM")[0]] if bearing else [],
                "sources": [f"{top['doc_id']} p.{top['pages'][0]}"]}
        return {"status": "answered", "answer": out, "sources": sources,
                "trace": s["trace"] + [f"answer written; citations kept {out['citations_kept']}, "
                                       f"removed {out['citations_removed']}"]}

    g = StateGraph(State)
    for name, fn in [("intake", intake), ("diagnose", diagnose), ("plan", plan), ("retrieve", retrieve),
                     ("absorb", absorb), ("decide", decide), ("ask", ask), ("answer", answer)]:
        g.add_node(name, fn)
    g.add_conditional_edges(START, lambda s: "absorb" if s.get("pending_check") else "intake",
                            {"absorb": "absorb", "intake": "intake"})
    g.add_edge("intake", "diagnose")
    g.add_edge("diagnose", "plan")
    g.add_edge("plan", "retrieve")
    g.add_edge("retrieve", "decide")
    g.add_edge("absorb", "decide")
    g.add_conditional_edges("decide", route, {"ask": "ask", "answer": "answer"})
    g.add_edge("ask", END)
    g.add_edge("answer", END)
    return g.compile()


class MistriSession:
    """One conversation. start() for the first message, reply() for each follow-up."""

    def __init__(self, tools: Tools | None = None):
        self.agent = build_agent(tools or Tools())
        self.state: State = {}

    def start(self, question: str, signal=None, fs: int = 12000, rpm: float = 1797.0,
              bearing: str = "6205", machine: str = "induction_motor") -> dict:
        self.state = self.agent.invoke({"question": question, "signal": signal, "fs": fs,
                                        "rpm": rpm, "bearing": bearing, "machine": machine})
        return self.state["answer"]

    def reply(self, text: str) -> dict:
        self.state = self.agent.invoke({**self.state, "reply": text})
        return self.state["answer"]
