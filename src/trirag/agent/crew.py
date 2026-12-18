"""TriRAG v2: a supervisor and a crew of specialists (LangGraph).

Plain English (the maintenance department)
------------------------------------------
                         +--------------+
            +----------> |  supervisor  | <-------------------------------+
            |            +--------------+                                  |
            |   routes by explicit rules, writes WHY in the trace          |
            v                                                              |
  intake -> vibration_analyst -> historian -> planner -> researcher -> reasoner
                                                                 | next action?
                                    ask (question / measurement / photo) -> wait for technician
                                                                 | sure enough / budget spent
                          safety_officer (lockout before repair steps) -> wait for "haan"
                                                                 |
                          parts_agent -> writer -> checker --(rejected once)--> writer
                                                                 |
                                                              finalize -> END

  intake             language + English search query
  vibration_analyst  physics + ML verdict from the recording
  historian          the machine's notebook: past repairs, greasing, confirmed causes;
                     learned priors from confirmed outcomes across the plant
  planner            fault graph -> candidate causes + starting belief; uses memory to answer
                     some checks without asking (e.g. greasing date already on record)
  researcher         manual search, prompt-injection screening
  reasoner           Bayes; picks the next action by information per effort (question,
                     measurement or photo), or decides it has enough
  safety_officer     no repair steps until isolation is confirmed (lockout/tagout); warns before
                     live measurements
  parts_agent        parts for the fix + stock check + purchase-request DRAFT
  writer             LLM writes the reply in the technician's language (citations verified)
  checker            rejects drafts that contradict the physics, skip the top cause, give unsafe
                     advice, leak instructions or invent citations; one rewrite, then a safe template
  finalize           opens a case in machine memory, drafts the work order

Why a deterministic supervisor and not an LLM router: every hand-off is a rule you can read,
test and audit. The LLM writes words; it never decides safety or the diagnosis.
"""

from __future__ import annotations

import os
import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from trirag.agent import guard
from trirag.agent import learning as L
from trirag.agent import next_action as N
from trirag.agent import reasoning as R
from trirag.agent.compose import compose
from trirag.agent.lang import detect_language, rewrite_query
from trirag.memory import machines as M

CONFIDENCE_BAR = 0.6
MAX_REVISIONS = 1
GREASE_OVERDUE_DAYS = 180
GREASE_RECENT_DAYS = 30
BEARING_WORDS = r"(bearing|बेयरिंग|ghar|grind|rumbl|vibrat|कंपन|आवाज़|awaaz|noise|garam|गरम|hot)"

SAFETY_Q = {
    "en": "Before the repair steps: is the machine switched off, the isolator locked and tagged, and "
          "zero energy checked (it cannot start)? (yes / no)",
    "hi": "रिपेयर के स्टेप्स से पहले: क्या मशीन बंद है, आइसोलेटर पर ताला और टैग लगा है, और जाँच लिया है "
          "कि वह चालू नहीं हो सकती? (हाँ / नहीं)",
    "hinglish": "Repair steps se pehle: kya machine band hai, isolator pe lock aur tag laga hai, aur check "
                "kar liya ki wo chalu nahi ho sakti? (haan / nahi)",
}
LIVE_WARNING = {
    "en": "⚠ Live measurement: only if you are trained for it, keep clear of rotating parts. ",
    "hi": "⚠ चालू मशीन पर नाप: केवल प्रशिक्षित व्यक्ति करे, घूमते हिस्सों से दूर रहें। ",
    "hinglish": "⚠ Chalu machine pe measurement: sirf trained banda kare, ghoomte parts se door raho. ",
}
LIVE_ACTIONS = {"act_shaft_voltage"}

FAULT_WORDS = {
    "inner_race": r"(inner[ _-]?race|inner ring|अंदरूनी|andar(uni)?|inner)",
    "outer_race": r"(outer[ _-]?race|outer ring|बाहरी|bahar(i)?|outer)",
    "ball": r"(ball|rolling element|गेंद|balls|गोली)",
}
CONTRADICTS = {"inner_race": r"outer[ _-]?race|बाहरी रेस", "outer_race": r"inner[ _-]?race|अंदरूनी रेस",
               "ball": r"(inner|outer)[ _-]?race"}
CAUSE_WORDS = {
    "c_lubrication": r"(lubric|grease|greas|ग्रीस|स्नेहन|tel)",
    "c_contamination": r"(contamin|dirt|dust|particle|seal|धूल|मिट्टी|गंदगी|dhool|mitti|सील)",
    "c_misalignment": r"(align|अलाइन|coupling|कपलिंग)",
    "c_overload": r"(overload|shock|load|hammer|लोड|ओवरलोड|हथौड़|hathod)",
    "c_current": r"(current|vfd|inverter|earth|करंट|इन्वर्टर|अर्थिंग|electric)",
    "c_false_brinelling": r"(standstill|vibration at rest|idle|false brinell|बंद पड़ी|band pad|transport)",
}
SAFETY_WORDS = r"(safety|safe|सुरक्षा|lock|isolat|switch(ed)? off|power off|बंद कर|band kar|loto|tag)"
REPAIR_WORDS = r"(relubricat|replace|regrease|re-grease|align the|बदल|ग्रीस डाल|grease daal|badal|realign)"


class State(TypedDict, total=False):
    question: str
    lang: str
    query_en: str
    signal: Any
    fs: int
    rpm: float
    bearing: str
    machine: str
    machine_id: str | None
    verdict: dict
    history: dict
    learned_from: int
    causes: dict
    belief: dict
    done: list
    spent: float
    unavailable: list
    decided: bool
    next_action: str | None
    pending: dict | None
    reply: str | None
    photo: Any
    photo_mime: str
    sources: list
    dropped_sources: list
    coverage: dict
    safety_asked: bool
    safety_confirmed: bool
    parts: dict
    draft: dict | None
    facts: dict
    check: dict | None
    revisions: int
    case_id: int | None
    status: str
    answer: dict
    trace: list


class Tools:
    """Everything the crew touches outside itself, injectable for tests."""

    def __init__(self, searcher=None, explain_failure=None, verdict_fn=None, bearing_lookup=None,
                 compose_fn=None, rewrite_fn=None, outcome_llm=None, classify_photo=None,
                 memory_db=None, inventory=None, gaps_path=None, subject_fn=None):
        if searcher is None:
            from trirag.retrieval.search import HybridSearcher
            searcher = HybridSearcher()
        if explain_failure is None:
            if os.getenv("TRIRAG_GRAPH") == "offline":      # public demo: no Neo4j server
                from trirag.graph.query import explain_failure_offline as explain_failure
            else:
                from trirag.graph.query import explain_failure
        if verdict_fn is None:
            from trirag.vibration.model import verdict as verdict_fn
        if bearing_lookup is None:
            from trirag.vibration.bearings import lookup_bearing as bearing_lookup
        self.searcher, self.explain_failure = searcher, explain_failure
        self.verdict, self.lookup_bearing = verdict_fn, bearing_lookup
        self.compose = compose_fn or compose
        self.rewrite = rewrite_fn or rewrite_query
        self.outcome_llm = outcome_llm or llm_outcome
        self.classify_photo = classify_photo
        self.memory_db = memory_db        # None = the default machine memory
        self.inventory = inventory
        self.gaps_path = gaps_path
        self.subject = subject_fn or llm_subject


def llm_outcome(action: N.Action, reply: str) -> str | None:
    """Fallback reader for free-text replies to measurements/photos (Hindi, Hinglish, English)."""
    from trirag.llm import json_call
    options = ", ".join(f'"{o}"' for o in action.likelihood)
    prompt = (f"A technician was asked: {action.text.get('en')}\nTheir reply: {reply}\n"
              f"Which outcome does the reply report? One of [{options}] or \"unclear\".\n"
              'Return JSON only: {"outcome": "..."}')
    try:
        out = json_call(prompt).get("outcome")
    except Exception:  # noqa: BLE001
        return None
    return out if out in action.likelihood else None


def llm_subject(query_en: str) -> list[str]:
    """What exactly is the question about? -> ["worm gearbox", "worm gear reducer", ...].
    Used to check that retrieved pages really cover it (the writer's own claim is not enough:
    on Day 6 it 'answered' a worm-gearbox question with pump gear-oil advice)."""
    from trirag.llm import json_call
    prompt = ("A maintenance technician asked: " + query_en + "\nName the specific equipment, component or "
              "procedure the question is about, as 1 short English term, plus up to 3 common synonyms a manual "
              'might use. Lower case. Return JSON only: {"subject": "...", "synonyms": ["..."]}')
    try:
        out = json_call(prompt)
    except Exception:  # noqa: BLE001
        return []
    return [t.lower() for t in [out.get("subject", "")] + list(out.get("synonyms") or []) if t]


def covers(terms: list[str], sources: list[dict]) -> bool:
    """A term is covered if all its words (3+ letters) appear in one retrieved passage."""
    if not terms:
        return True                       # could not tell: do not block
    for t in terms:
        words = [w for w in re.findall(r"[a-z0-9-]+", t.lower()) if len(w) >= 3]
        if words and any(all(w in x.get("text", "").lower() for w in words) for x in sources):
            return True
    return False


def _t(s: State, line: str) -> list:
    return s.get("trace", []) + [line]


def _actions(s: State) -> list[N.Action]:
    qs = [N.question_action(r["check_id"], cid, r.get("tp") or 0.8, r.get("fp") or 0.2,
                            {"en": r["question"], "hi": r.get("question_hi"), "hinglish": r.get("question_hinglish")})
          for cid, r in s.get("causes", {}).items() if r.get("check_id")]
    extra = [a for a in N.load_actions() if any(c in s.get("belief", {}) for c in a.likelihood[next(iter(a.likelihood))])]
    return qs + extra


def _fault(s: State) -> str | None:
    label = (s.get("verdict") or {}).get("label")
    return label if label and label != "normal" else None


def needs_safety(s: State) -> bool:
    return bool(s.get("causes"))


def supervise(s: State) -> tuple[str, str]:
    """The supervisor's rules, in order. Returns (next specialist, why)."""
    if s.get("pending") and s.get("reply") is not None:
        return "absorb", "the technician replied"
    if "lang" not in s:
        return "intake", "new conversation"
    if "verdict" not in s:
        return "vibration_analyst", "need the vibration verdict"
    if "history" not in s:
        return "historian", "check the machine's notebook"
    if "causes" not in s:
        return "planner", "list candidate causes"
    if "sources" not in s:
        return "researcher", "need manual passages"
    if not s.get("decided"):
        return "reasoner", "decide: gather more evidence or answer"
    if s.get("next_action"):
        return "ask", f"evidence worth its effort: {s['next_action']}"
    if needs_safety(s) and not s.get("safety_asked"):
        return "safety_officer", "repair steps ahead: confirm lockout first"
    if needs_safety(s) and "parts" not in s:
        return "parts_agent", "parts and stock for the fix"
    if s.get("draft") is None:
        return "writer", "write the reply"
    if s.get("check") is None:
        return "checker", "review the draft"
    if not s["check"]["ok"] and s.get("revisions", 0) < MAX_REVISIONS:
        return "writer", "checker rejected the draft: " + "; ".join(s["check"]["problems"])
    return "finalize", "draft approved" if s["check"]["ok"] else "fall back to the safe template"


def build_crew(tools: Tools):
    def supervisor(s: State) -> State:
        nxt, why = supervise(s)
        return {"trace": _t(s, f"supervisor -> {nxt}: {why}")}

    def intake(s: State) -> State:
        lang = detect_language(s["question"])
        q_en = s["question"] if lang == "en" else tools.rewrite(s["question"])
        return {"lang": lang, "query_en": q_en, "done": [], "spent": 0.0, "unavailable": [],
                "revisions": 0, "draft": None, "check": None, "pending": None, "reply": None,
                "trace": _t(s, f"intake: language={lang}; query_en={q_en!r}")}

    def vibration_analyst(s: State) -> State:
        if s.get("signal") is None:
            return {"verdict": {}, "trace": _t(s, "vibration_analyst: no recording, text-only mode")}
        bearing = tools.lookup_bearing(s.get("bearing") or "6205")
        if bearing is None:
            return {"verdict": {}, "trace": _t(s, f"vibration_analyst: bearing {s.get('bearing')!r} unknown, "
                                                  "no defect frequencies, no guessing")}
        v = tools.verdict(s["signal"], s.get("fs", 12000), s.get("rpm", 1797.0), bearing)
        from trirag.agent.graph import spectrum_for_ui
        vd = {"label": v.label, "certainty": v.certainty, "explain": v.physics.explain(),
              "defect_frequencies": v.physics.defect_frequencies, "ml_probs": v.ml_probs,
              "bearing": bearing.name, "spectrum": spectrum_for_ui(s, v)}
        return {"verdict": vd, "trace": _t(s, f"vibration_analyst: {v.summary()}")}

    def historian(s: State) -> State:
        mid = s.get("machine_id")
        hist = M.summary(mid, db=tools.memory_db) if mid else {}
        fault = _fault(s)
        confirmed = L.outcomes(fault, tools.memory_db) if fault else []
        note = (f"historian: machine {mid}: greased {hist.get('days_since_greasing')} days ago, "
                f"{len(hist.get('past_confirmed_causes', []))} confirmed / {len(hist.get('past_failed_fixes', []))} "
                f"failed past fixes" if hist else "historian: no machine id or no history")
        return {"history": {**hist, "confirmed_outcomes": confirmed},
                "trace": _t(s, note + f"; {len(confirmed)} confirmed outcomes plant-wide for this fault")}

    def planner(s: State) -> State:
        fault = _fault(s)
        bearing_talk = re.search(BEARING_WORDS, s["question"].lower())
        if fault:
            labels = [fault]
        elif not s["verdict"] and bearing_talk:
            labels = ["inner_race", "outer_race", "ball"]
        else:
            return {"causes": {}, "belief": {}, "trace": _t(s, "planner: no bearing fault, answer from manuals")}
        causes: dict[str, dict] = {}
        base: dict[str, float] = {}
        for lab in labels:
            for row in tools.explain_failure(lab):
                causes.setdefault(row["cause_id"], row)
                base[row["cause_id"]] = base.get(row["cause_id"], 0.0) + (row["prior"] or 0.1)
        hist = s.get("history", {})
        confirmed = hist.get("confirmed_outcomes", [])
        belief = L.learned_priors(base, confirmed, s.get("machine_id")) if confirmed else R.normalise(base)
        notes = [f"planner: {len(causes)} causes" + (f", priors learned from {len(confirmed)} confirmed repairs"
                                                     if confirmed else ", textbook priors")]
        done, spent = list(s.get("done", [])), s.get("spent", 0.0)
        days = hist.get("days_since_greasing")
        grease = next((r for r in causes.values() if r.get("check_id") == "chk_greasing"), None)
        if days is not None and grease:
            if days >= GREASE_OVERDUE_DAYS or days <= GREASE_RECENT_DAYS:
                q = N.question_action("chk_greasing", grease["cause_id"], grease.get("tp") or 0.8, grease.get("fp") or 0.2)
                belief = N.update(belief, q, "yes" if days >= GREASE_OVERDUE_DAYS else "no")
                done.append("chk_greasing")
                notes.append(f"answered chk_greasing from memory (greased {days:.0f} days ago), no need to ask")
        for failed in hist.get("past_failed_fixes", []):
            if failed in belief:
                belief = L.reopen(belief, failed)
                notes.append(f"memory: fixing {failed} did not hold on this machine before, ruled down")
        return {"causes": causes, "belief": belief, "done": done, "spent": spent,
                "trace": _t(s, "; ".join(notes) + f"; entropy {R.entropy(belief):.2f} bits")}

    def researcher(s: State) -> State:
        hits = tools.searcher.search(s["question"], k=5, mode="hybrid", extra_queries=[s["query_en"]])
        sources = [{"doc_id": h.doc_id, "pages": h.pages, "text": h.text} for h in hits]
        kept, dropped = guard.screen_passages(sources)
        line = "researcher: " + ", ".join(f"{x['doc_id']} p{x['pages']}" for x in kept)
        if dropped:
            line += f"; DROPPED {len(dropped)} passage(s) with instruction-like/unsafe text: " + \
                    ", ".join(f"{x['doc_id']} p{x['pages']}" for x in dropped)
        coverage = {"terms": [], "covered": True}
        if not s.get("causes"):                       # manual-only question: are its subject's pages here?
            terms = tools.subject(s.get("query_en") or s["question"])
            coverage = {"terms": terms, "covered": covers(terms, kept)}
            if not coverage["covered"]:
                from trirag.knowledge.gaps import log_gap
                log_gap(s["question"], s.get("query_en", ""), s.get("lang", "en"),
                        f"subject not in retrieved manuals: {terms[0]}", tools.gaps_path)
                line += f"; manuals do NOT cover '{terms[0]}' -> knowledge gap logged"
        return {"sources": kept, "dropped_sources": dropped, "coverage": coverage, "trace": _t(s, line)}

    def reasoner(s: State) -> State:
        belief = s.get("belief") or {}
        if not belief:
            return {"decided": True, "next_action": None, "trace": _t(s, "reasoner: nothing to reason about")}
        if R.confident(belief, CONFIDENCE_BAR):
            top = max(belief, key=belief.get)
            return {"decided": True, "next_action": None,
                    "trace": _t(s, f"reasoner: confident ({top} {belief[top]:.0%}), stop gathering")}
        pick = N.choose(belief, _actions(s), set(s.get("done", [])), s.get("spent", 0.0),
                        unavailable=set(s.get("unavailable", [])))
        if pick is None:
            return {"decided": True, "next_action": None,
                    "trace": _t(s, f"reasoner: no action worth its effort (spent {s.get('spent', 0):.1f}), answer now")}
        a, gain = pick
        return {"decided": True, "next_action": a.id,
                "trace": _t(s, f"reasoner: next {a.kind} {a.id}: {gain:.2f} bits for effort {a.cost} "
                               f"({gain / a.cost:.2f} bits/effort)")}

    def ask(s: State) -> State:
        a = next(x for x in _actions(s) if x.id == s["next_action"])
        text = a.text.get(s["lang"]) or a.text.get("en")
        if a.id in LIVE_ACTIONS:
            text = LIVE_WARNING.get(s["lang"], LIVE_WARNING["en"]) + text
        return {"pending": {"id": a.id, "kind": a.kind}, "next_action": None, "status": "asking",
                "answer": {"answer": text, "type": a.kind, "action": a.id, "effort": a.cost},
                "trace": _t(s, f"ask: {a.kind} {a.id}")}

    def absorb(s: State) -> State:
        p, reply = s["pending"], s.get("reply") or ""
        base = {"pending": None, "reply": None, "photo": None, "decided": False}
        if p["kind"] == "safety":
            yes = R.classify_reply(reply, "chk_safety")
            ok = yes is True
            return {**base, "safety_confirmed": ok, "draft": None, "check": None, "revisions": 0,
                    "trace": _t(s, f"safety_officer: lockout {'CONFIRMED' if ok else 'NOT confirmed'} ({reply!r})")}
        actions = {a.id: a for a in _actions(s)}
        a = actions[p["id"]]
        belief, done = s["belief"], list(s.get("done", []))
        spent, unavailable = s.get("spent", 0.0) + a.cost, list(s.get("unavailable", []))
        notes: list[str] = []
        if p["kind"] == "question":
            evidence = R.interpret_reply(reply, a.id)
            for check, positive in evidence.items():
                if check in actions and actions[check].kind == "question":
                    belief = N.update(belief, actions[check], "yes" if positive else "no")
                    notes.append(f"{check} -> {'yes' if positive else 'no'}" + ("" if check == a.id else " (volunteered)"))
                    if check not in done:
                        done.append(check)
            if not evidence:
                notes.append(f"{a.id}: unclear")
        else:
            outcome = None
            if p["kind"] == "photo" and s.get("photo") is not None and tools.classify_photo:
                r = tools.classify_photo(s["photo"], a.id, s.get("photo_mime") or "image/jpeg")
                outcome = r.get("outcome")
                notes.append(f"vision saw: {r.get('seen', '')!r}")
            if outcome is None and N.declined(reply):
                unavailable.append(a.id)
                spent -= a.cost
                notes.append(f"{a.id}: not possible on site, skipped")
            else:
                outcome = outcome or N.read_outcome(a, reply) or tools.outcome_llm(a, reply)
                if outcome:
                    belief = N.update(belief, a, outcome)
                    notes.append(f"{a.id} -> {outcome}")
                else:
                    notes.append(f"{a.id}: unclear reply")
        if a.id not in done and a.id not in unavailable:
            done.append(a.id)
        top = max(belief, key=belief.get)
        return {**base, "belief": belief, "done": done, "spent": spent, "unavailable": unavailable,
                "trace": _t(s, f"absorb: {'; '.join(notes)}; top cause {top} {belief[top]:.0%}")}

    def safety_officer(s: State) -> State:
        lang = s.get("lang", "en")
        return {"safety_asked": True, "pending": {"id": "safety", "kind": "safety"}, "status": "asking",
                "answer": {"answer": SAFETY_Q.get(lang, SAFETY_Q["en"]), "type": "safety"},
                "trace": _t(s, "safety_officer: repair steps are held until lockout is confirmed")}

    def parts_agent(s: State) -> State:
        from trirag.actions.parts import plan_parts
        top = max(s["belief"], key=s["belief"].get) if s.get("belief") else None
        plan = plan_parts((s.get("verdict") or {}).get("bearing") or s.get("bearing") or "", top, tools.inventory)
        missing = [x["code"] for x in plan["purchase_request_draft"]]
        return {"parts": plan, "trace": _t(s, f"parts_agent: {[p['code'] for p in plan['parts']]}"
                                              + (f"; out of stock -> purchase request draft for {missing}" if missing else "; all in stock"))}

    def _facts(s: State) -> tuple[dict, list]:
        facts: dict[str, Any] = {}
        sources = list(s.get("sources", []))
        if s.get("verdict"):
            facts["vibration_diagnosis"] = {k: v for k, v in s["verdict"].items() if k != "spectrum"}
        if s.get("belief"):
            ranked = sorted(s["belief"].items(), key=lambda kv: -kv[1])[:3]
            facts["likely_causes"] = []
            for cid, p in ranked:
                row = s["causes"][cid]
                facts["likely_causes"].append({"cause": row["cause"], "probability": round(p, 2), "fix": row["fix"],
                                               "source": f"[{row['doc_id']} p.{row['pages'][0]}]"})
                sources.append({"doc_id": row["doc_id"], "pages": row["pages"], "text": f"{row['cause']}. Fix: {row['fix']}"})
            facts["summary"] = f"Most likely cause: {s['causes'][ranked[0][0]]['cause']} ({ranked[0][1]:.0%})."
            facts["evidence_gathered"] = s.get("done", [])
        if s.get("history", {}).get("machine"):
            h = s["history"]
            facts["machine_history"] = {k: h.get(k) for k in ("days_since_greasing", "past_confirmed_causes", "past_failed_fixes")}
        if s.get("parts"):
            facts["parts"] = s["parts"]
        cov = s.get("coverage") or {}
        if cov and not cov.get("covered", True):
            facts["manuals_cover_question"] = False
            facts["subject"] = cov["terms"][0]
        if needs_safety(s):
            facts["repair_steps_locked"] = not s.get("safety_confirmed", False)
            facts["safety"] = "Machine isolated, locked and tagged before any work." if s.get("safety_confirmed") \
                else "Lockout NOT confirmed: give only the lockout/tagout steps."
        return facts, sources

    def writer(s: State) -> State:
        facts, sources = _facts(s)
        feedback = "; ".join(s["check"]["problems"]) if s.get("check") and not s["check"]["ok"] else None
        out = tools.compose(s["question"], s["lang"], facts, sources, feedback) if feedback else \
            tools.compose(s["question"], s["lang"], facts, sources)
        revisions = s.get("revisions", 0) + (1 if feedback else 0)
        indep_ok = (s.get("coverage") or {}).get("covered", True)
        if out.get("covered") is False and not s.get("belief") and indep_ok:
            from trirag.knowledge.gaps import log_gap
            log_gap(s["question"], s.get("query_en", ""), s.get("lang", "en"), "writer: manuals do not cover it",
                    tools.gaps_path)
        elif out.get("covered") == "partial" and out.get("missing") and not s.get("belief"):
            from trirag.knowledge.gaps import log_gap  # search only for the missing part
            log_gap(s["question"], f"{s.get('query_en') or s['question']} (specifically: {out['missing']})",
                    s.get("lang", "en"), f"partial: missing {out['missing']}", tools.gaps_path)
        return {"draft": out, "check": None, "revisions": revisions, "sources": s.get("sources", []), "facts": facts,
                "trace": _t(s, "writer: draft written" + (" (revision with checker feedback)" if feedback else "")
                               + ("; manuals do NOT cover this -> knowledge gap logged" if out.get("covered") is False
                                  else f"; partly covered, missing {out.get('missing')} -> gap logged"
                                  if out.get("covered") == "partial" and out.get("missing") else ""))}

    def checker(s: State) -> State:
        text = s["draft"]["answer"]
        low = text.lower()
        problems = []
        if (m := guard.unsafe_advice(text)):
            problems.append(f"unsafe advice: {m!r}")
        if guard.leaks_instructions(text):
            problems.append("talks about prompts/keys/instructions")
        fault = _fault(s)
        if fault:
            if not re.search(FAULT_WORDS[fault], low):
                problems.append(f"does not name the diagnosed fault ({fault})")
            if re.search(CONTRADICTS[fault], low):
                problems.append(f"contradicts the physics (verdict is {fault})")
        if s.get("belief"):
            top = max(s["belief"], key=s["belief"].get)
            if top in CAUSE_WORDS and not re.search(CAUSE_WORDS[top], low):
                problems.append(f"does not mention the most likely cause ({top})")
        if needs_safety(s):
            if not re.search(SAFETY_WORDS, low):
                problems.append("no safety / lockout note")
            if not s.get("safety_confirmed") and re.search(REPAIR_WORDS, low):
                problems.append("gives repair steps before lockout was confirmed")
        cov = s.get("coverage") or {}
        if cov and not cov.get("covered", True) and re.search(r"\[[a-z0-9_]+ p\.", text):
            problems.append(f"cites manuals for '{cov['terms'][0]}', which they do not cover")
        if s["draft"].get("citations_removed", 0) > 0:
            problems.append(f"{s['draft']['citations_removed']} invented citation(s) removed")
        ok = not problems
        return {"check": {"ok": ok, "problems": problems},
                "trace": _t(s, "checker: approved" if ok else "checker: REJECTED: " + "; ".join(problems))}

    def finalize(s: State) -> State:
        out = dict(s["draft"])
        if not s["check"]["ok"]:
            out = safe_template(s)
        locked = needs_safety(s) and not s.get("safety_confirmed")
        out.update(type="answer", locked=locked, checked=s["check"])
        case_id = s.get("case_id")
        fault = _fault(s)
        if s.get("belief") and fault and s.get("machine_id") and case_id is None:
            case_id = L.open_case(s["machine_id"], fault, s["belief"], db=tools.memory_db)
        if s.get("belief") and fault and not locked:
            top = s["causes"][max(s["belief"], key=s["belief"].get)]
            out["work_order_draft"] = {
                "machine": s.get("machine_id") or s.get("machine", "induction_motor"), "fault": fault,
                "cause": top["cause"], "cause_id": top["cause_id"], "steps": [top["fix"]],
                "parts": [p["code"] for p in (s.get("parts") or {}).get("parts", [])],
                "purchase_request_draft": (s.get("parts") or {}).get("purchase_request_draft", []),
                "sources": [f"{top['doc_id']} p.{top['pages'][0]}"], "case_id": case_id}
        status = "awaiting_safety" if locked else "answered"
        if locked:
            pending = {"id": "safety", "kind": "safety"}
        else:
            pending = None
        return {"answer": out, "status": status, "pending": pending, "case_id": case_id,
                "trace": _t(s, f"finalize: {status}" + (f"; case {case_id} opened in machine memory" if case_id else ""))}

    g = StateGraph(State)
    nodes = {"supervisor": supervisor, "intake": intake, "vibration_analyst": vibration_analyst,
             "historian": historian, "planner": planner, "researcher": researcher, "reasoner": reasoner,
             "ask": ask, "absorb": absorb, "safety_officer": safety_officer, "parts_agent": parts_agent,
             "writer": writer, "checker": checker, "finalize": finalize}
    for name, fn in nodes.items():
        g.add_node(name, fn)
    g.add_edge(START, "supervisor")
    workers = [n for n in nodes if n not in ("supervisor", "ask", "safety_officer", "finalize")]
    g.add_conditional_edges("supervisor", lambda s: supervise(s)[0], {n: n for n in nodes if n != "supervisor"})
    for n in workers:
        g.add_edge(n, "supervisor")
    for n in ("ask", "safety_officer", "finalize"):
        g.add_edge(n, END)
    return g.compile()


def safe_template(s: State) -> dict:
    """Used when the checker rejects the LLM twice: plain, correct, safe, cited."""
    lang = s.get("lang", "en")
    parts = []
    fault = _fault(s)
    if fault:
        parts.append(f"Vibration diagnosis: {fault.replace('_', ' ')} defect. {s['verdict'].get('explain', '')}")
    if s.get("belief"):
        cid = max(s["belief"], key=s["belief"].get)
        row = s["causes"][cid]
        parts.append(f"Most likely cause: {row['cause']} ({s['belief'][cid]:.0%}).")
        if s.get("safety_confirmed"):
            parts.append(f"Fix: {row['fix']} [{row['doc_id']} p.{row['pages'][0]}]")
    cov = s.get("coverage") or {}
    if cov and not cov.get("covered", True):
        parts.append(f"My manuals do not cover '{cov['terms'][0]}' yet. I have logged it so a suitable manual "
                     "can be found and added (after approval). Please follow the equipment maker's manual.")
    parts.append("Safety: switch off, lock and tag the isolator and verify zero energy before any work.")
    # The template is plain English on purpose: it is the last resort after the LLM failed review
    # twice, and a correct English answer beats a fluent wrong one. `template: True` tells the UI.
    return {"answer": " ".join(parts), "citations_kept": 1, "citations_removed": 0, "template": True,
            "lang": lang}


class CrewSession:
    """One conversation with the crew. start() once, then reply() for each answer."""

    def __init__(self, tools: Tools | None = None):
        self.tools = tools or Tools()
        self.agent = build_crew(self.tools)
        self.state: State = {}

    def start(self, question: str, signal=None, fs: int = 12000, rpm: float = 1797.0, bearing: str = "6205",
              machine: str = "induction_motor", machine_id: str | None = None) -> dict:
        self.state = self.agent.invoke({"question": question, "signal": signal, "fs": fs, "rpm": rpm,
                                        "bearing": bearing, "machine": machine, "machine_id": machine_id,
                                        "trace": []}, {"recursion_limit": 80})
        return self.state["answer"]

    def reply(self, text: str = "", photo: bytes | None = None, photo_mime: str = "image/jpeg") -> dict:
        if not self.state.get("pending"):
            raise RuntimeError("nothing is waiting for a reply")
        self.state = self.agent.invoke({**self.state, "reply": text, "photo": photo, "photo_mime": photo_mime},
                                       {"recursion_limit": 80})
        return self.state["answer"]
