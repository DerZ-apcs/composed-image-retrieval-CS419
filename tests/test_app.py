"""Kiểm tra backend demo bằng engine giả và các hàm trộn, không cần GPU."""
import io, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("fastapi"); pytest.importorskip("httpx")
from fastapi.testclient import TestClient
from app import engine as E
from app.fake import FakeEngine
from app.server import create_app
from cir.private import config as C
from cir.private import rerank


@pytest.fixture(scope="module")
def web():
    return TestClient(create_app(FakeEngine(n=150, delay=0.001)))


def wait(web, job):
    for _ in range(200):
        job = web.get(f"/api/jobs/{job['id']}").json()
        if job["done"]:
            return job
        time.sleep(0.02)
    raise AssertionError("job không xong")


def png(size=(80, 60)):
    b = io.BytesIO(); Image.new("RGB", size, "red").save(b, "PNG"); return b.getvalue()


def test_full_flow(web):
    ref = web.post("/api/refs", content=png()).json()["id"]
    first = web.post("/api/search", json={"text": "in blue", "refs": [{"upload": ref}], "core": True}).json(); assert len(first["items"]) == 50
    r = wait(web, first); assert r["error"] is None and r["phases"] == ["stage1", "paraphrase", "judges", "core"] and len(r["rewrites"]) == 3
    assert len({x["id"] for x in r["items"]}) == 50 and [x["rank"] for x in r["items"]] == list(range(1, 51)) and sum(x["scored"] for x in r["items"]) == 15


def test_gallery_reference_never_returned(web):
    gid = web.post("/api/search", json={"text": "chair", "paraphrase": False}).json()["items"][0]["id"]
    r = wait(web, web.post("/api/search", json={"text": "chair", "refs": [{"gallery": gid}]}).json()); assert gid not in {x["id"] for x in r["items"]}


def test_new_query_cancels_old_one(web):
    q = {"text": "a", "refs": [{"gallery": "sample0001"}], "session": "s", "cands": 30}
    a, b = web.post("/api/search", json=q).json(), web.post("/api/search", json={**q, "text": "b"}).json()
    assert wait(web, a)["error"] == "cancelled" and wait(web, b)["error"] is None


def test_bad_input(web):
    assert web.post("/api/refs", content=b"not an image").status_code == 400 and web.post("/api/search", json={}).status_code == 400
    assert web.post("/api/search", json={"text": "x", "refs": [{"upload": "../../etc/passwd"}]}).status_code == 404
    assert web.post("/api/search", json={"text": "x", "cands": 500}).status_code == 422 and web.get("/img/nope").status_code == 404


def test_blend_equals_submission_formula():
    rng = np.random.default_rng(0)
    for multi in (False, True):
        s, a, b, c = rng.random(20), rng.normal(size=20), rng.normal(size=20), rng.normal(size=C.CORE_M)
        d = SimpleNamespace(n_q=1, nb=[[]], multi=np.array([multi])); order, blend = rerank.base_ranking(np.arange(20)[None], s[None], {"rrA": a[None], "rrB": b[None]}, d)
        mine = E.blend(s, [a, b], C.W_JUDGE, multi); assert np.array_equal(np.argsort(-mine, kind="stable"), order[0]) and np.allclose(np.sort(mine)[::-1], blend[0])
        top = -np.sort(-rng.random(C.CORE_M)); out = rerank.merge_core(np.arange(50)[None], np.pad(top, (0, 20))[None], c[None], d)
        assert np.array_equal(np.argsort(-E.merge_core(top, c, multi), kind="stable"), out[0, :C.CORE_M])


def test_parse_rewrites():
    out = "Here are three:\n1. Same shirt in blue\n- \"The shirt, but blue\"\nmake it blue.\n3) A blue version\nExtra one"
    assert E.parse_rewrites(out, "Make it blue") == ["Same shirt in blue", "The shirt, but blue", "A blue version"]


def test_same_picture():
    im = Image.fromarray(np.random.default_rng(0).integers(0, 255, (12, 10, 3), np.uint8)).resize((400, 480), Image.BICUBIC); b = io.BytesIO(); im.resize((250, 300)).save(b, "JPEG", quality=70)
    assert E.same_picture(im, Image.open(b))
    a = Image.new("RGB", (300, 300), "white"); d = ImageDraw.Draw(a); d.ellipse([90, 90, 210, 210], fill="red"); c = Image.new("RGB", (300, 300), "white"); ImageDraw.Draw(c).ellipse([90, 90, 210, 210], fill="green")
    assert not E.same_picture(a, c)
    t = a.copy(); ImageDraw.Draw(t).rectangle([10, 10, 45, 45], fill="blue"); assert not E.same_picture(a, t)


def test_same_photo_survives_crop_but_not_recolor():
    pytest.importorskip("cv2"); rng = np.random.default_rng(1); im = Image.new("RGB", (400, 500), (230, 225, 215)); d = ImageDraw.Draw(im)
    for _ in range(150):
        x, y = rng.integers(0, 380), rng.integers(0, 480); w, h = rng.integers(8, 60, 2); d.rectangle([int(x), int(y), int(x + w), int(y + h)], fill=tuple(rng.integers(0, 255, 3).tolist()))
    crop = im.crop((40, 60, 360, 480)).resize((512, 672)); screen = Image.new("RGB", (400, 700), "black"); screen.paste(im, (0, 100)); r, g, b = im.split()
    f = E.features; assert E.same_photo(f(im), f(crop)) and E.same_photo(f(im), f(screen)) and not E.same_photo(f(im), f(Image.merge("RGB", (g, b, r)))) and not E.same_photo(f(im), f(im.transpose(Image.ROTATE_90).resize((400, 500)).transpose(Image.FLIP_LEFT_RIGHT)))


def test_rewrites_drop_label():
    assert E.parse_rewrites("Request: Smooth leather boots\nRevised Request: Leather version\n**Rewrite 3:** In leather\nShoes: smooth leather", "Make these smooth leather") == ["Smooth leather boots", "Leather version", "In leather"]
