"""The public demo (Hugging Face Space): rate limits, switched-off web actions, embedded Qdrant."""

import pytest
from fastapi import HTTPException

from trirag.api import app as A


class FakeReq:
    def __init__(self, ip):
        self.headers = {"x-forwarded-for": ip}
        self.client = None


def test_rate_limit_only_in_demo(monkeypatch):
    monkeypatch.setattr(A, "DEMO", False)
    monkeypatch.setattr(A, "_calls", {})
    for _ in range(100):
        A._rate_limit(FakeReq("1.1.1.1"))          # no limit when running locally


def test_rate_limit_per_visitor_and_overall(monkeypatch):
    monkeypatch.setattr(A, "DEMO", True)
    monkeypatch.setattr(A, "_calls", {})
    monkeypatch.setattr(A, "PER_IP_PER_HOUR", 2)
    monkeypatch.setattr(A, "GLOBAL_PER_HOUR", 3)
    A._rate_limit(FakeReq("1.1.1.1"))
    A._rate_limit(FakeReq("1.1.1.1"))
    with pytest.raises(HTTPException) as e:
        A._rate_limit(FakeReq("1.1.1.1"))
    assert e.value.status_code == 429 and "you have" in e.value.detail
    A._rate_limit(FakeReq("2.2.2.2"))               # 3rd call overall
    with pytest.raises(HTTPException) as e:
        A._rate_limit(FakeReq("3.3.3.3"))
    assert "the demo has" in e.value.detail


def test_web_search_and_approvals_are_off_in_demo(monkeypatch):
    monkeypatch.setattr(A, "DEMO", True)
    with pytest.raises(HTTPException) as e:
        A.propose()
    assert e.value.status_code == 403
    with pytest.raises(HTTPException):
        A.decide_proposal(1, "approve")
    assert A.demo_info()["demo"] is True


def test_embedded_qdrant_is_shared(monkeypatch, tmp_path):
    from trirag.retrieval import index as I
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "q"))
    monkeypatch.setattr(I, "_LOCAL_CLIENT", None)
    assert I.qdrant() is I.qdrant()


def test_offline_graph_is_used_when_asked(monkeypatch):
    from trirag.agent.crew import Tools
    from trirag.graph.query import explain_failure_offline
    monkeypatch.setenv("TRIRAG_GRAPH", "offline")
    t = Tools(searcher=object(), verdict_fn=lambda *a, **k: None, bearing_lookup=lambda b: None)
    assert t.explain_failure is explain_failure_offline
    assert t.explain_failure("outer_race")


def test_ollama_can_be_switched_off(monkeypatch):
    from trirag import llm
    monkeypatch.setenv("OLLAMA_DISABLED", "1")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(llm, "CACHE", llm.CACHE.parent / "llm_cache_test_empty")
    with pytest.raises(RuntimeError):
        llm.json_call("hello", retries=1)
