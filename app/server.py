"""Backend của demo. Kết quả trả theo từng bước: Stage 1 ngay lập tức, rồi câu tự viết lại, hai judge, Core-Reranker.

  python -m app.server --fake                 # thử giao diện, không cần GPU
  python -m app.server --data … --images … --embs … --off off_all.npy --bge bge_all.npy --lora … [--deltas …]
"""
import argparse, io, sys, tempfile, threading, time, uuid
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field
from typing import Optional
from app.engine import Cancelled, REPORT_PARAMS_B

MAX_BYTES, MAX_PIXELS, KEEP = 15 * 2**20, 60_000_000, 300


class Ref(BaseModel):
    upload: Optional[str] = None
    gallery: Optional[str] = None


class Query(BaseModel):
    text: str = Field("", max_length=500)
    refs: list[Ref] = Field(default_factory=list, max_length=2)
    session: str = Field("", max_length=64)
    rerank: bool = True
    cands: int = Field(15, ge=5, le=30)
    weight: float = Field(0.65, ge=0, le=1)
    paraphrase: bool = True
    core: bool = False
    hide_copies: bool = True
    balance: float = Field(0, ge=-1, le=1)      # âm: nghiêng về ảnh 1, dương: ảnh 2


def create_app(engine):
    app = FastAPI(title="CIR Studio"); up = Path(tempfile.mkdtemp(prefix="cir_ref_")); jobs, latest, guard = OrderedDict(), {}, threading.Lock()

    @app.get("/api/status")
    def status():
        return {"mode": engine.mode, "gpu": engine.gpu, "gallery": len(engine.ids), "params_b": REPORT_PARAMS_B if engine.shared else None, "core": bool(engine.core), "memory_gb": engine.memory_gb()}

    @app.post("/api/refs")
    async def add_ref(req: Request):
        buf = bytearray()
        async for part in req.stream():
            buf += part
            if len(buf) > MAX_BYTES:
                raise HTTPException(413, "Image is larger than 15 MB")
        try:
            im = Image.open(io.BytesIO(bytes(buf)))
            assert im.width * im.height <= MAX_PIXELS and max(im.size) <= 50 * min(im.size)
            im = ImageOps.exif_transpose(im).convert("RGB")
        except Exception:
            raise HTTPException(400, "Cannot read this image")
        im.thumbnail((1600, 1600)); k = uuid.uuid4().hex; im.save(up / f"{k}.jpg", quality=95)
        for old in sorted(up.glob("*.jpg"), key=lambda p: p.stat().st_mtime)[:-KEEP]:
            old.unlink(missing_ok=True)
        return {"id": k}

    @app.get("/img/{gid}")
    def image(gid: str, w: int = 320):
        if gid not in engine.pos:
            raise HTTPException(404)
        try:
            im = Image.open(engine.path(engine.pos[gid])).convert("RGB")
        except OSError:
            im = Image.new("RGB", (64, 64), "#ddd")
        im.thumbnail((max(64, min(w, 1024)),) * 2); b = io.BytesIO(); im.save(b, "JPEG", quality=85)
        return Response(b.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})

    def resolve(refs):
        paths, own = [], []
        for r in refs:
            if r.gallery is not None:
                if r.gallery not in engine.pos:
                    raise HTTPException(404, "Unknown gallery image")
                own.append(engine.pos[r.gallery]); paths.append(engine.path(own[-1]))
            else:
                k = r.upload or ""; p = up / f"{k}.jpg"
                if len(k) != 32 or not k.isalnum() or not p.exists():
                    raise HTTPException(404, "Reference image expired, please add it again")
                paths.append(p)
        return paths, own

    def publish(job, phase, idx, score, k=None):
        """k: số ảnh đầu đã được chấm lại; phần còn lại giữ thứ tự và điểm cũ."""
        first = job["first"]
        job["items"] = [{"id": engine.ids[int(i)], "rank": n + 1, "firstRank": first.get(int(i), (None, None))[0], "first": first.get(int(i), (None, None))[1],
                         "score": float(s), "scored": bool(k and n < k)} for n, (i, s) in enumerate(zip(idx[:50], score[:50]))]
        job["phase"] = phase; job["phases"].append(phase); job["version"] += 1

    def background(job, o, st, idx, score):
        def step(n):
            job["progress"][0] += n
            if job["cancel"]:
                raise Cancelled
        try:
            if o["paraphrase"] and o["text"]:
                job["doing"] = "paraphrase"; r = engine.paraphrase(o, st); job["rewrites"] = st.get("rewrites", [])
                if r:
                    idx, score = r; publish(job, "paraphrase", idx, score)
            if o["rerank"] and o["text"] and o["paths"]:
                import numpy as np
                step(0); k = min(o["cands"], len(idx)); job["doing"], job["progress"] = "judges", [0, 2 * k]; t = time.perf_counter()
                top, s = engine.rerank(idx, score, o, step); st["ms"]["judges"] = (time.perf_counter() - t) * 1000
                join = lambda a, b: np.concatenate([a, b]); publish(job, "judges", join(top, idx[k:]), join(s, score[k:]), k)
                if o["core"] and engine.core:
                    m = min(10, k); job["doing"], job["progress"] = "core", [0, m]; t = time.perf_counter()
                    head, hs = engine.core_rerank(top[:m], s[:m], o, step); st["ms"]["core"] = (time.perf_counter() - t) * 1000
                    publish(job, "core", join(join(head, top[m:]), idx[k:]), join(join(hs, s[m:]), score[k:]), k)
        except Cancelled:
            job["error"] = "cancelled"
        except Exception as e:
            print("Lỗi:", repr(e), flush=True); job["error"] = "The re-ranking step failed; showing the last good result."
        job["memory_gb"] = engine.memory_gb(); job["doing"] = None; job["done"] = True

    def view(job):
        return {k: dict(v) if k == "ms" else v for k, v in job.items() if k not in ("first", "cancel")}

    @app.post("/api/search")
    def search(q: Query):
        text = q.text.strip(); paths, own = resolve(q.refs)
        if not text and not paths:
            raise HTTPException(400, "Add an image or a description first")
        o = dict(q.model_dump(exclude={"refs", "session"}), text=text, paths=paths, own=own); st = {"ms": {}}; jid = uuid.uuid4().hex
        job = {"id": jid, "phase": None, "phases": [], "version": 0, "doing": None, "progress": [0, 0], "rewrites": [], "items": [], "ms": st["ms"], "hidden": 0, "error": None, "done": False, "memory_gb": [], "cancel": False}
        with guard:         # câu mới của cùng một người thì dừng câu cũ
            if q.session and latest.get(q.session) in jobs:
                jobs[latest[q.session]]["cancel"] = True
            jobs[jid] = job; latest[q.session or jid] = jid
            while len(jobs) > KEEP:
                jobs.popitem(last=False)
            while len(latest) > KEEP:
                latest.pop(next(iter(latest)))
        idx, score = engine.stage1(o, st); job["first"] = {int(i): (n + 1, float(s)) for n, (i, s) in enumerate(zip(idx, score))}
        job["hidden"] = len(st["hide"] - set(own)); publish(job, "stage1", idx, score)
        threading.Thread(target=background, args=(job, o, st, idx, score), daemon=True).start()
        return view(job)

    @app.get("/api/jobs/{jid}")
    def poll(jid: str):
        if jid not in jobs:
            raise HTTPException(404)
        return view(jobs[jid])

    app.mount("/", StaticFiles(directory=ROOT / "app" / "static", html=True))
    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fake", action="store_true"); ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=8000)
    for x, h in (("data", "queries.csv, images.csv"), ("images", "ảnh PinPoint"), ("embs", "zs/ và ft/"), ("off", "off_all.npy"), ("bge", "bge_all.npy"), ("lora", "p5_qwen3_v2_multidomain"), ("deltas", "thư mục có delta_*.pt")):
        ap.add_argument(f"--{x}", help=h)
    ap.add_argument("--no-core", action="store_true"); ap.add_argument("--no-check", action="store_true"); a = ap.parse_args()
    if a.fake:
        from app.fake import FakeEngine
        engine = FakeEngine()
    else:
        miss = [x for x in ("data", "images", "embs", "off", "bge", "lora") if not getattr(a, x)]
        if miss:
            ap.error("thiếu --" + ", --".join(miss))
        from app.engine import Engine
        engine = Engine(a.data, a.images, a.embs, a.off, a.bge, a.lora, a.deltas, core=not a.no_core)
        if not a.no_check:
            low = engine.selfcheck(Path(a.data) / "queries.csv"); print("Cosine thấp nhất so với embedding đã nộp:", {k: round(v, 4) for k, v in low.items()}, flush=True)
            if min(low.values()) < 0.97:
                print("CẢNH BÁO: có tín hiệu lệch so với bản nộp", flush=True)
    import uvicorn
    print("SẴN SÀNG", flush=True); uvicorn.run(create_app(engine), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
