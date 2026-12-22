import asyncio

import numpy as np

from trirag.actions import work_orders
from trirag.intake.signal_file import load_signal
from trirag.live.stream import monitor
from trirag.vibration.bearings import lookup_bearing


def test_work_order_lifecycle(tmp_path):
    db = tmp_path / "wo.sqlite"
    o = work_orders.create("induction_motor", "inner_race", "Inadequate lubrication",
                           ["Relubricate"], ["6205-2RS"], db=db)
    assert o["status"] == "draft" and o["steps"] == ["Relubricate"]
    assert work_orders.set_status(o["id"], "approved", db=db)["status"] == "approved"
    assert len(work_orders.list_all(db=db)) == 1


def test_csv_signal_upload_with_header():
    csv = "accel_g\n" + "\n".join(str(v) for v in np.sin(np.arange(5000)))
    x = load_signal(csv.encode(), "sensor.csv")
    assert len(x) == 5000 and abs(x.mean()) < 1e-9


def test_live_monitor_alerts_only_after_confirmation():
    from tests.test_vibration import FS, RPM, impacts
    b = lookup_bearing("6205")
    rate = b.defect_frequencies(RPM)["BPFO"]
    sig = np.concatenate([np.random.default_rng(0).standard_normal(FS * 2),
                          impacts(rate, seconds=5.0)])
    events = list(monitor(sig, FS, RPM, b, confirm=3))
    alerts = [e for e in events if e["alert"]]
    assert len(alerts) == 1 and alerts[0]["t"] >= 4 and alerts[0]["label"] == "outer_race"


def test_mcp_server_exposes_tools():
    from trirag.mcp_server.server import mcp
    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert {"diagnose_vibration", "search_manuals", "explain_fault", "ask_trirag", "reply_trirag",
            "create_work_order", "machine_history", "record_repair", "run_watchdog", "knowledge_gaps"} <= names
    assert not any("approve" in n for n in names)          # approvals stay with a person


CSV = ("\n".join("0.0" for _ in range(12000))).encode()


def _crew_tools(tmp_path):
    from tests.test_crew import FakeSearcher, fake_verdict, good_writer
    from trirag.agent import crew as C
    from trirag.graph.query import explain_failure_offline
    return C.Tools(searcher=FakeSearcher(), explain_failure=explain_failure_offline,
                   verdict_fn=fake_verdict("inner_race"), bearing_lookup=lookup_bearing, compose_fn=good_writer,
                   rewrite_fn=lambda t: t, outcome_llm=lambda a, r: None, memory_db=tmp_path / "m.sqlite", subject_fn=lambda q: [])


def _client(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    import trirag.actions.work_orders as WO
    import trirag.api.app as A
    from trirag.memory import machines as M
    monkeypatch.setattr(M, "DB", tmp_path / "m.sqlite")
    monkeypatch.setattr(WO, "DB", tmp_path / "wo.sqlite")
    import trirag.knowledge.extend as E
    import trirag.knowledge.gaps as G
    import trirag.watchdog.watchdog as W
    monkeypatch.setattr(W, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(G, "GAPS", tmp_path / "gaps.jsonl")
    monkeypatch.setattr(E, "PROPOSALS", tmp_path / "proposals.json")
    monkeypatch.setattr(A, "tools", lambda: _crew_tools(tmp_path))
    return TestClient(A.app, base_url="http://localhost", client=("127.0.0.1", 50000))


def test_api_crew_conversation_with_safety_gate(monkeypatch, tmp_path):
    c = _client(monkeypatch, tmp_path)
    r = c.post("/api/sessions", data={"text": "bearing garam ho raha hai aur awaaz aa rahi hai"},
               files={"vibration": ("v.csv", CSV, "text/csv")})
    assert r.status_code == 200 and r.json()["status"] == "asking"
    sid = r.json()["session_id"]
    for _ in range(12):
        body = r.json()
        if not body["pending"]:
            break
        r = c.post(f"/api/sessions/{sid}/reply", data={"text": "haan" if body["pending"]["kind"] == "safety" else "nahi"})
    assert r.json()["status"] == "answered" and r.json()["safety_confirmed"] is True
    assert r.json()["answer"]["work_order_draft"]["parts"]
    assert c.post(f"/api/sessions/{sid}/reply", data={"text": "x"}).status_code == 409
    assert c.get("/").status_code == 200


def test_api_machines_cases_and_watchdog(monkeypatch, tmp_path):
    c = _client(monkeypatch, tmp_path)
    assert c.post("/api/machines", json={"id": "pump_3", "name": "Pump 3"}).json()["id"] == "pump_3"
    assert c.post("/api/machines/pump_3/greasing", data={"grease": "LGMT2"}).status_code == 200
    r = c.post("/api/sessions", data={"text": "pump bearing noisy", "machine_id": "pump_3"},
               files={"vibration": ("v.csv", CSV, "text/csv")})
    sid = r.json()["session_id"]
    for _ in range(12):
        body = r.json()
        if not body["pending"]:
            break
        r = c.post(f"/api/sessions/{sid}/reply", data={"text": "haan" if body["pending"]["kind"] == "safety" else "nahi"})
    case_id = r.json()["case_id"]
    assert any(x["case_id"] == case_id for x in c.get("/api/cases").json())
    rep = c.post(f"/api/cases/{case_id}/repair", data={"cause_id": "c_lubrication"}).json()
    assert rep["status"] == "watching"
    assert c.get("/api/machines/pump_3").json()["summary"]["days_since_greasing"] is not None
    assert "machines" in c.post("/api/watchdog/run").json()


def test_api_knowledge_ingest_needs_approval(monkeypatch, tmp_path):
    from trirag.knowledge import extend as E
    c = _client(monkeypatch, tmp_path)
    E.save([{"id": 1, "status": "proposed", "doc_id": "kb_x", "title": "X", "url": "https://x/y.pdf",
             "for_questions": ["q"], "staged_pdf": str(tmp_path / "x.pdf")}])
    assert c.post("/api/knowledge/proposals/1/ingest").status_code == 403


def test_lexicon_fixes_whisper_spellings():
    from trirag.intake.lexicon import fix_terms
    heard = "मोतर से घर घर की आवाज आ रही है और बेरिंग गरम हो रहा है।"
    assert fix_terms(heard) == "मोटर से घर घर की आवाज आ रही है और बेयरिंग गरम हो रहा है।"
    assert fix_terms("motor bearing hot") == "motor bearing hot"
