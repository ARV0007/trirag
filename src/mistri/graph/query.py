"""Walk the fault graph. These are the functions the agent calls.

  explain_failure(diagnosis_label) -> causes (with prior weight), the check that confirms each,
                                      the fix, and the manual pages behind them
  related_manual_advice(diagnosis_label) -> troubleshooting-table rows from pump/motor manuals
                                      reached through SIMILAR_TO symptom links
"""

from __future__ import annotations

import json

from mistri.graph.build import driver

EXPLAIN = """
MATCH (f:FailureMode {diagnosis_label:$label})-[r:CAUSED_BY]->(c:Cause)
OPTIONAL MATCH (c)-[:CONFIRMED_BY]->(k:Check)
OPTIONAL MATCH (c)-[:REMEDY]->(x:Fix)
RETURN f.name AS failure_mode, f.name_hi AS failure_mode_hi,
       c.id AS cause_id, c.name AS cause, c.name_hi AS cause_hi, c.iso_mode AS iso_mode,
       r.prior AS prior, c.doc_id AS doc_id, c.pages AS pages,
       k.id AS check_id, k.question AS question, k.question_hi AS question_hi, k.answers AS answers,
       x.name AS fix, x.pages AS fix_pages
ORDER BY r.prior DESC
"""

RELATED = """
MATCH (f:FailureMode {diagnosis_label:$label})-[:SHOWS]->(:Symptom)-[l:SIMILAR_TO]->(s:Symptom)
MATCH (s)-[pc:POSSIBLE_CAUSE]->(c:Cause)
OPTIONAL MATCH (c)-[:REMEDY]->(x:Fix)
RETURN s.name AS symptom, c.name AS cause, x.name AS remedy, pc.doc_id AS doc_id, pc.page AS page,
       l.score AS link_score
ORDER BY l.score DESC LIMIT $limit
"""


def explain_failure(label: str) -> list[dict]:
    with driver() as drv:
        rows = drv.execute_query(EXPLAIN, label=label).records
    out = []
    for r in rows:
        d = dict(r)
        d["answers"] = json.loads(d["answers"]) if d.get("answers") else {}
        out.append(d)
    return out


def related_manual_advice(label: str, limit: int = 10) -> list[dict]:
    with driver() as drv:
        return [dict(r) for r in drv.execute_query(RELATED, label=label, limit=limit).records]


if __name__ == "__main__":
    import sys
    lab = sys.argv[1] if len(sys.argv) > 1 else "inner_race"
    for row in explain_failure(lab):
        print(f"- {row['cause']} (prior {row['prior']}) -> ask: {row['question_hi']}  [{row['doc_id']} p{row['pages']}]")
    print("\nfrom manuals:")
    for row in related_manual_advice(lab):
        print(f"- {row['symptom']} -> {row['cause']} -> {row['remedy']}  [{row['doc_id']} p{row['page']}]")
