"""Load the fault graph into Neo4j.

Two layers go in:
  1. seed.json      hand-curated core: vibration failure modes -> causes -> checks -> fixes,
                    every node citing an SKF page
  2. extracted.json troubleshooting-table rows from the pump and motor manuals
                    (Symptom)-[:POSSIBLE_CAUSE]->(Cause)-[:REMEDY]->(Fix)

Then one linking step joins them: observed symptoms in the seed ("bearing running hot") are
connected to similar symptoms extracted from the manuals using BGE-M3 similarity, so a walk
can start from a vibration diagnosis and reach advice from any manual.

Run on the Mac:  uv run python -m mistri.graph.build
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()
ROOT = Path(__file__).resolve().parents[3]
SEED = Path(__file__).with_name("seed.json")
EXTRACTED = ROOT / "data" / "processed" / "graph" / "extracted.json"
# Seed symptom -> manual symptoms it should connect to. Day 2 used embedding similarity and
# linked "bearing running hot" to "stator winding very hot"; Day 3's stricter threshold gave 0 links.
# Explicit, readable rules are more trustworthy for six seed symptoms (Day 4 decision).
LINK_RULES = {
    "sym_noise_grinding": {"include": r"(nois|vibrat)", "exclude": r"humming"},
    "sym_bearing_hot": {"include": r"(bearing|overheats and seizes)", "exclude": r"^$"},
}

LABELS = ["Machine", "Component", "FailureMode", "Symptom", "Cause", "Check", "Fix",
          "SparePart", "Source"]


def slug(s: str, prefix: str) -> str:
    return prefix + "_" + re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:60]


def driver():
    return GraphDatabase.driver(os.getenv("NEO4J_URI", "bolt://localhost:7687"),
                                auth=(os.getenv("NEO4J_USER", "neo4j"),
                                      os.getenv("NEO4J_PASSWORD", "mistri-dev-pass")))


def seed_statements(seed: dict) -> list[tuple[str, dict]]:
    """Cypher statements (query, params) for the curated layer. Pure: easy to unit-test."""
    st: list[tuple[str, dict]] = []
    for m in seed["machines"]:
        st.append(("MERGE (n:Machine {id:$id}) SET n.name=$name, n.name_hi=$name_hi", m))
    for c in seed["components"]:
        st.append(("MERGE (n:Component {id:$id}) SET n.name=$name, n.bearing_designation=$bd",
                   {"id": c["id"], "name": c["name"], "bd": c.get("bearing_designation")}))
        for mid in c["machines"]:
            st.append(("MATCH (m:Machine {id:$m}),(c:Component {id:$c}) MERGE (m)-[:HAS_COMPONENT]->(c)",
                       {"m": mid, "c": c["id"]}))
    for s in seed["symptoms"]:
        st.append(("MERGE (n:Symptom {id:$id}) SET n.name=$name, n.name_hi=$name_hi, n.kind=$kind, n.layer='seed'",
                   {"id": s["id"], "name": s["name"], "name_hi": s.get("name_hi"), "kind": s["kind"]}))
    for f in seed["failure_modes"]:
        st.append(("MERGE (n:FailureMode {id:$id}) SET n.name=$name, n.name_hi=$name_hi, n.diagnosis_label=$label",
                   {"id": f["id"], "name": f["name"], "name_hi": f["name_hi"], "label": f["diagnosis_label"]}))
        for c in f["components"]:
            st.append(("MATCH (c:Component {id:$c}),(f:FailureMode {id:$f}) MERGE (c)-[:CAN_FAIL_AS]->(f)",
                       {"c": c, "f": f["id"]}))
        for s in f["symptoms"]:
            st.append(("MATCH (f:FailureMode {id:$f}),(s:Symptom {id:$s}) MERGE (f)-[:SHOWS]->(s)",
                       {"f": f["id"], "s": s}))
    for k in seed["checks"]:
        st.append(("MERGE (n:Check {id:$id}) SET n.question=$q, n.question_hi=$qh, n.question_hinglish=$qg, n.answers=$a, n.tp=$tp, n.fp=$fp",
                   {"id": k["id"], "q": k["question"], "qh": k["question_hi"], "qg": k.get("question_hinglish"), "tp": k.get("p_yes_if_cause", 0.8), "fp": k.get("p_yes_if_not", 0.2),
                    "a": json.dumps(k["answers"])}))
    for x in seed["fixes"]:
        src = x["source"]
        st.append(("MERGE (n:Fix {id:$id}) SET n.name=$name, n.doc_id=$doc, n.pages=$pages, n.layer='seed'",
                   {"id": x["id"], "name": x["name"], "doc": src["doc_id"], "pages": src["pages"]}))
    for c in seed["causes"]:
        src = c["source"]
        st.append(("MERGE (n:Cause {id:$id}) SET n.name=$name, n.name_hi=$name_hi, n.iso_mode=$iso, "
                   "n.doc_id=$doc, n.pages=$pages, n.layer='seed'",
                   {"id": c["id"], "name": c["name"], "name_hi": c["name_hi"], "iso": c["iso_mode"],
                    "doc": src["doc_id"], "pages": src["pages"]}))
        for fm, w in c["failure_modes"].items():
            st.append(("MATCH (f:FailureMode {id:$f}),(c:Cause {id:$c}) MERGE (f)-[r:CAUSED_BY]->(c) SET r.prior=$w",
                       {"f": fm, "c": c["id"], "w": w}))
        st.append(("MATCH (c:Cause {id:$c}),(k:Check {id:$k}) MERGE (c)-[:CONFIRMED_BY]->(k)",
                   {"c": c["id"], "k": c["check"]}))
        st.append(("MATCH (c:Cause {id:$c}),(x:Fix {id:$x}) MERGE (c)-[:REMEDY]->(x)",
                   {"c": c["id"], "x": c["fix"]}))
        for p in src["pages"]:
            st.append(("MERGE (s:Source {id:$sid}) SET s.doc_id=$doc, s.page=$p "
                       "WITH s MATCH (c:Cause {id:$c}) MERGE (c)-[:FROM]->(s)",
                       {"sid": f"{src['doc_id']}#p{p}", "doc": src["doc_id"], "p": p, "c": c["id"]}))
    for sp in seed["spare_parts"]:
        st.append(("MERGE (n:SparePart {id:$id}) SET n.name=$name WITH n "
                   "MATCH (c:Component {id:$c}) MERGE (c)-[:SPARE]->(n)",
                   {"id": sp["id"], "name": sp["name"], "c": sp["for_component"]}))
    return st


def extracted_statements(entries: list[dict]) -> list[tuple[str, dict]]:
    st: list[tuple[str, dict]] = []
    for e in entries:
        sid = slug(e["machine"] + " " + e["symptom"], "sym")
        src = f"{e['doc_id']}#p{e['page']}"
        st.append(("MERGE (s:Symptom {id:$id}) SET s.name=$name, s.kind='observed', s.layer='manual' "
                   "WITH s MATCH (m:Machine {id:$m}) MERGE (m)-[:HAS_SYMPTOM]->(s)",
                   {"id": sid, "name": e["symptom"], "m": e["machine"]}))
        st.append(("MERGE (src:Source {id:$src}) SET src.doc_id=$doc, src.page=$p "
                   "WITH src MATCH (s:Symptom {id:$id}) MERGE (s)-[:FROM]->(src)",
                   {"src": src, "doc": e["doc_id"], "p": e["page"], "id": sid}))
        for c in e["causes"]:
            cid = slug(e["machine"] + " " + c["cause"], "cause")
            st.append(("MERGE (c:Cause {id:$cid}) SET c.name=$name, c.layer='manual', c.doc_id=$doc, c.pages=[$p] "
                       "WITH c MATCH (s:Symptom {id:$sid}) MERGE (s)-[:POSSIBLE_CAUSE {doc_id:$doc, page:$p}]->(c)",
                       {"cid": cid, "name": c["cause"], "doc": e["doc_id"], "p": e["page"], "sid": sid}))
            if c.get("remedy"):
                fid = slug(e["machine"] + " " + c["remedy"], "fix")
                st.append(("MERGE (x:Fix {id:$fid}) SET x.name=$name, x.layer='manual', x.doc_id=$doc, x.pages=[$p] "
                           "WITH x MATCH (c:Cause {id:$cid}) MERGE (c)-[:REMEDY]->(x)",
                           {"fid": fid, "name": c["remedy"], "doc": e["doc_id"], "p": e["page"], "cid": cid}))
    return st


def link_rules_matches(manual: list[dict]) -> list[tuple[str, str]]:
    """(seed_symptom_id, manual_symptom_id) pairs from LINK_RULES. Pure: unit-tested."""
    pairs = []
    for seed_id, rule in LINK_RULES.items():
        for m in manual:
            name = m["name"].lower()
            if re.search(rule["include"], name) and not re.search(rule["exclude"], name):
                pairs.append((seed_id, m["id"]))
    return pairs


def link_symptoms(session) -> int:
    """Connect seed symptoms to manual symptoms with the explicit LINK_RULES."""
    manual = session.run("MATCH (s:Symptom {layer:'manual'}) RETURN s.id AS id, s.name AS name").data()
    pairs = link_rules_matches(manual)
    for a, b in pairs:
        session.run("MATCH (a:Symptom {id:$a}),(b:Symptom {id:$b}) MERGE (a)-[r:SIMILAR_TO]->(b) "
                    "SET r.score=1.0, r.method='rule'", a=a, b=b)
    return len(pairs)


def main() -> int:
    seed = json.loads(SEED.read_text())
    entries = json.loads(EXTRACTED.read_text())["entries"] if EXTRACTED.exists() else []
    with driver() as drv, drv.session() as s:
        s.run("MATCH (n) DETACH DELETE n")
        for label in LABELS:
            s.run(f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{label}) REQUIRE n.id IS UNIQUE")
        for q, p in seed_statements(seed) + extracted_statements(entries):
            s.run(q, **p)
        linked = link_symptoms(s)
        counts = s.run("MATCH (n) RETURN labels(n)[0] AS label, count(*) AS n ORDER BY label").data()
        rels = s.run("MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS n ORDER BY type").data()
    print("nodes:", {c["label"]: c["n"] for c in counts})
    print("relationships:", {r["type"]: r["n"] for r in rels})
    print(f"SIMILAR_TO links: {linked}")
    print("GRAPH_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
