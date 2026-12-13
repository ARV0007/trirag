import asyncio

import numpy as np

from mistri.actions import work_orders
from mistri.intake.signal_file import load_signal
from mistri.live.stream import monitor
from mistri.vibration.bearings import lookup_bearing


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
    from mistri.mcp_server.server import mcp
    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert {"diagnose_vibration", "search_manuals", "explain_fault", "ask_mistri",
            "reply_mistri", "create_work_order"} <= names


def test_api_session_roundtrip_with_fake_tools(monkeypatch):
    from fastapi.testclient import TestClient

    import mistri.agent.graph as G
    import mistri.api.app as A
    from mistri.graph.query import explain_failure_offline
    from tests.test_agent import FakeSearcher

    monkeypatch.setattr(G, "rewrite_query", lambda t: t)
    monkeypatch.setattr(G, "compose", lambda q, lang, facts, src: {
        "answer": "ok [skf_bearing_damage p.64]", "citations_kept": 1, "citations_removed": 0})
    monkeypatch.setattr(A, "tools", lambda: G.Tools(searcher=FakeSearcher(),
                                                    explain_failure=explain_failure_offline,
                                                    verdict_fn=lambda *a: None,
                                                    bearing_lookup=lookup_bearing))
    c = TestClient(A.app)
    r = c.post("/api/sessions", data={"text": "bearing garam ho raha hai aur awaaz aa rahi hai"})
    assert r.status_code == 200 and r.json()["status"] == "asking"
    sid = r.json()["session_id"]
    for _ in range(3):
        r = c.post(f"/api/sessions/{sid}/reply", data={"text": "nahi"})
        if r.json()["status"] == "answered":
            break
    assert r.json()["status"] == "answered"
    assert c.get("/").status_code == 200


def test_lexicon_fixes_whisper_spellings():
    from mistri.intake.lexicon import fix_terms
    heard = "मोतर से घर घर की आवाज आ रही है और बेरिंग गरम हो रहा है।"
    assert fix_terms(heard) == "मोटर से घर घर की आवाज आ रही है और बेयरिंग गरम हो रहा है।"
    assert fix_terms("motor bearing hot") == "motor bearing hot"
