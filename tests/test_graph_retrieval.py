import json

from mistri.graph.build import SEED, extracted_statements, seed_statements, slug
from mistri.graph.extract import grounded
from mistri.retrieval.index import to_sparse
from mistri.retrieval.search import rrf


def test_rrf_rewards_agreement_between_lists():
    fused = dict(rrf([["a", "b", "c"], ["b", "a", "d"]]))
    assert fused["a"] == fused["b"]                 # rank 1+2 in both
    assert fused["a"] > fused["c"] > 0
    assert max(fused, key=fused.get) in {"a", "b"}


def test_rrf_single_list_keeps_order():
    assert [k for k, _ in rrf([["x", "y", "z"]])] == ["x", "y", "z"]


def test_to_sparse_sorts_and_drops_zero_weights():
    idx, val = to_sparse({"9": 0.5, "3": 0.2, "7": 0.0})
    assert idx == [3, 9] and val == [0.2, 0.5]


def test_grounding_accepts_copied_and_rejects_invented_text():
    page = "Little or no discharge. Casing not initially filled with water. (Fill pump casing, prime pump)"
    assert grounded("Casing not filled with water", page)
    assert grounded("Fill pump casing and prime pump", page)
    assert not grounded("Replace the variable frequency drive firmware", page)
    assert grounded(None, page)


def test_seed_references_are_consistent():
    seed = json.loads(SEED.read_text())
    ids = {k: {x["id"] for x in seed[k]} for k in
           ("machines", "components", "failure_modes", "symptoms", "causes", "checks", "fixes")}
    for f in seed["failure_modes"]:
        assert set(f["symptoms"]) <= ids["symptoms"]
        assert set(f["components"]) <= ids["components"]
    for c in seed["causes"]:
        assert c["check"] in ids["checks"] and c["fix"] in ids["fixes"]
        assert set(c["failure_modes"]) <= ids["failure_modes"]
        assert c["source"]["pages"], "every cause must cite a page"
    for k in seed["checks"]:
        for effect in k["answers"].values():
            assert set(effect) <= ids["causes"]
    labels = {f["diagnosis_label"] for f in seed["failure_modes"]}
    assert labels == {"inner_race", "outer_race", "ball"}   # matches the vibration brain


def test_statements_are_parameterised():
    seed = json.loads(SEED.read_text())
    st = seed_statements(seed) + extracted_statements(
        [{"doc_id": "d", "page": 1, "machine": "centrifugal_pump", "symptom": "No water",
          "causes": [{"cause": "Not primed", "remedy": "Prime pump"}]}])
    assert len(st) > 50
    assert all("$" in q for q, _ in st)              # values never pasted into Cypher text
    assert slug("Pump: No water!", "sym") == "sym_pump_no_water"


def test_link_rules_connect_the_right_symptoms():
    from mistri.graph.build import link_rules_matches
    manual = [{"id": "a", "name": "Pump vibrates or is noisy."},
              {"id": "b", "name": "Stator winding becomes very hot under load"},
              {"id": "c", "name": "Worn motor bearings"},
              {"id": "d", "name": "The stator current oscillates. Motor presents a humming noise"}]
    pairs = set(link_rules_matches(manual))
    assert ("sym_noise_grinding", "a") in pairs
    assert ("sym_bearing_hot", "c") in pairs
    assert not any(m == "b" for _, m in pairs)        # heat alone is not a bearing symptom
    assert not any(m == "d" for _, m in pairs)        # electrical hum excluded
