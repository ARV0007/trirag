"""Holes found in the December 2026 security audit; each of these failed before its fix."""

import io
import socket

import numpy as np
import pytest
from fastapi.testclient import TestClient

from trirag.api import app as A
from trirag.api import security as S
from trirag.knowledge import extend as E


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    for k in ("TRIRAG_API_TOKEN", "TRIRAG_DEMO"):
        monkeypatch.delenv(k, raising=False)


def remote():
    return TestClient(A.app, base_url="http://trirag.example", client=("203.0.113.9", 50000))


def local():
    return TestClient(A.app, base_url="http://localhost", client=("127.0.0.1", 50000))


@pytest.mark.parametrize("method,path", [
    ("GET", "/"), ("GET", "/api/work-orders"), ("POST", "/api/work-orders/1/status"), ("POST", "/api/sessions"),
    ("POST", "/api/knowledge/proposals/1/approve"), ("POST", "/api/machines"), ("POST", "/api/watchdog/run")])
def test_strangers_can_not_use_the_api(method, path, monkeypatch):
    assert remote().request(method, path).status_code == 503
    monkeypatch.setenv("TRIRAG_API_TOKEN", "t0ken")
    r = remote().request(method, path)
    assert r.status_code == 401 and "Basic" in r.headers["www-authenticate"]


def test_a_browser_and_a_script_can_log_in(monkeypatch):
    monkeypatch.setenv("TRIRAG_API_TOKEN", "t0ken")
    assert remote().get("/", auth=("aman", "t0ken")).status_code == 200
    assert remote().get("/", headers={"Authorization": "Bearer t0ken"}).status_code == 200
    assert remote().get("/api/demo-info").status_code == 200          # Docker's health check


def test_a_web_page_can_not_drive_the_local_app():
    evil = {"Origin": "https://evil.example"}
    assert local().post("/api/knowledge/proposals/1/approve", headers=evil).status_code == 403
    assert local().get("/", headers={"Host": "rebound.evil.example"}).status_code == 503
    assert local().get("/").status_code == 200


def test_the_public_demo_stays_public(monkeypatch):
    monkeypatch.setenv("TRIRAG_DEMO", "1")
    assert remote().get("/").status_code == 200


def test_uploads_are_judged_by_their_bytes():
    c = local()
    fake = {"nameplate": ("plate.jpg", b"<script>alert(1)</script>", "image/jpeg")}
    assert c.post("/api/sessions", data={"text": "x"}, files=fake).status_code == 415
    assert c.post("/api/sessions", files={"audio": ("note.sh", b"x", "audio/mp4")}).status_code == 415
    broken = {"vibration": ("v.mat", b"not a mat file", "application/octet-stream")}
    assert c.post("/api/sessions", data={"text": "x"}, files=broken).status_code == 400
    assert S.image_type(b"\xff\xd8\xff\xe0rest") == "image/jpeg" and S.image_type(b"GIF89a") is None


def test_an_oversized_upload_is_refused(monkeypatch):
    monkeypatch.setattr(S, "MAX_BODY", 1000)
    r = local().post("/api/sessions", data={"text": "x"}, files={"vibration": ("v.csv", b"1\n" * 5000, "text/csv")})
    assert r.status_code == 413


def test_a_small_mat_file_can_not_unpack_into_gigabytes(monkeypatch):
    import scipy.io as sio

    from trirag.intake import signal_file
    monkeypatch.setattr(signal_file, "MAX_SAMPLES", 100_000)
    buf = io.BytesIO()
    sio.savemat(buf, {"X097_DE_time": np.zeros((500_000, 1))}, do_compression=True)
    assert len(buf.getvalue()) < 10_000
    with pytest.raises(ValueError, match="too long"):
        signal_file.load_signal(buf.getvalue(), "bomb.mat")


@pytest.mark.parametrize("url", ["http://127.0.0.1:6333/x.pdf", "http://169.254.169.254/latest", "http://10.0.0.5/a.pdf",
                                 "http://[::1]/a.pdf", "http://[::ffff:127.0.0.1]/a.pdf", "ftp://example.com/a.pdf"])
def test_manual_downloads_never_reach_the_private_network(url):
    data, why = E.fetch_pdf(url)
    assert data is None and why.startswith("refused")


def test_a_name_that_resolves_inside_is_refused_and_so_is_a_redirect(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("192.168.1.4", 443))])
    assert "private" in E.public_address("https://innocent.example/manual.pdf")
    with pytest.raises(OSError):
        E._CheckedRedirects().redirect_request(None, None, 302, "", {}, "https://innocent.example/x")
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("93.184.216.34", 443))])
    assert E.public_address("https://innocent.example/manual.pdf") is None


def test_a_made_up_forwarded_address_does_not_buy_more_questions():
    assert S.visitor_ip("1.2.3.4, 8.8.8.8", "10.0.0.1") == "8.8.8.8"
    assert S.visitor_ip("9.9.9.9, 8.8.8.8, 10.0.0.7", "10.0.0.1") == "8.8.8.8"
    assert S.visitor_ip(None, "10.0.0.1") == "10.0.0.1" and S.visitor_ip("junk", "p") == "p"


def test_bad_ids_are_client_errors(monkeypatch, tmp_path):
    from trirag.actions import work_orders as WO
    monkeypatch.setattr(WO, "DB", tmp_path / "wo.sqlite")
    monkeypatch.setattr(E, "PROPOSALS", tmp_path / "p.json")
    c = local()
    assert c.post("/api/work-orders/999/status", data={"status": "approved"}).status_code == 404
    assert c.post("/api/work-orders/999/status", data={"status": "hacked"}).status_code == 400
    assert c.post("/api/knowledge/proposals/999/approve").status_code == 404
