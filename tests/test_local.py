"""Trang localhost: chuyển tiếp tới server GPU, lưu lại, rồi phát lại khi server đã tắt."""
import io, json, sys, threading, time
from pathlib import Path
import pytest
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
uvicorn = pytest.importorskip("uvicorn"); pytest.importorskip("fastapi")
from app.fake import FakeEngine
from app.local import Bridge, Fail
from app.server import create_app


def finish(b, j):
    while not j["done"]:
        time.sleep(0.02); j = b.view(j["id"])
    return j


def test_record_then_replay(tmp_path):
    e = FakeEngine(n=150, delay=0.002); e.mode = "live"; srv = uvicorn.Server(uvicorn.Config(create_app(e), port=8123, log_level="error")); th = threading.Thread(target=srv.run, daemon=True); th.start()
    while not srv.started:
        time.sleep(0.05)
    b = Bridge("http://127.0.0.1:8123", tmp_path); im = io.BytesIO(); Image.new("RGB", (50, 40), "red").save(im, "PNG"); ref = b.add_ref(im.getvalue())["id"]
    with pytest.raises(Fail):
        b.add_ref(b"khong phai anh")
    q = {"text": "in blue", "refs": [{"upload": ref}, {"gallery": "sample0003"}], "session": "s", "rerank": True, "cands": 15, "paraphrase": True, "balance": 0.5}
    b.sent[ref] = "0" * 32       # giả lập Kaggle khởi động lại, ảnh cũ đã mất
    live = finish(b, b.search(q)); assert live["error"] is None and live["phases"][-1] == "judges"
    for _ in range(100):
        if len(list((tmp_path / "img").glob("*.jpg"))) >= 50 and (tmp_path / "img" / "sample0003_320.jpg").exists():
            break
        time.sleep(0.05)
    srv.should_exit = True; th.join()
    off = Bridge(None, tmp_path); s = off.status(); assert s["mode"] == "recorded" and s["recorded"][0]["text"] == "in blue"
    first = off.search(dict(q, session="khác")); assert first["phases"] == ["stage1"]; again = finish(off, first)
    assert again["items"] == live["items"] and again["ms"] == live["ms"] and all(off.image(x["id"], 320)[:2] == b"\xff\xd8" for x in again["items"])
    with pytest.raises(Fail, match="not recorded"):
        off.search(dict(q, text="khác"))
    with pytest.raises(Fail):
        off.image("../status", 320)
    down = Bridge("http://127.0.0.1:8123", tmp_path); assert finish(down, down.search(q))["items"] == live["items"]       # có link nhưng Kaggle đã tắt


def test_dns_fallback(monkeypatch):
    """Nhà mạng không phân giải được, hoặc trả sai địa chỉ: hỏi DNS qua HTTPS rồi vẫn nối được."""
    import socket
    from app import local as L
    seen = []

    def fake(host, *a, **k):
        seen.append(host)
        if host.endswith(".gradio.live"):
            raise socket.gaierror("không có tên miền")
        return [host]
    monkeypatch.setattr(L, "_lookup", fake); monkeypatch.setattr(L, "resolve", lambda h: "9.9.9.9")
    assert L.lookup("abc.gradio.live", 443) == ["9.9.9.9"] and L.lookup("abc.trycloudflare.com", 443) == ["abc.trycloudflare.com"]
    monkeypatch.setattr(L, "FORCE", {"abc.trycloudflare.com"}); assert L.lookup("abc.trycloudflare.com", 443) == ["9.9.9.9"] and L.lookup("localhost", 1) == ["localhost"]


def test_second_link_is_used_when_first_is_dead(tmp_path):
    b = Bridge(["http://127.0.0.1:9", "http://127.0.0.1:8123"], tmp_path); e = FakeEngine(n=60, delay=0.001); srv = uvicorn.Server(uvicorn.Config(create_app(e), port=8123, log_level="error")); th = threading.Thread(target=srv.run, daemon=True); th.start()
    while not srv.started:
        time.sleep(0.05)
    assert b.status()["gallery"] == 60 and b.remote.endswith("8123") and "http://127.0.0.1:9" in b.why; srv.should_exit = True; th.join()
