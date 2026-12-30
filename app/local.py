"""Chạy trang demo ở localhost trên máy không có GPU mạnh. Chỉ cần Python 3.9+, không cài thêm gì.

  python3 local.py LINK1 [LINK2]     # tính trên Kaggle (dùng link đầu tiên vào được), mọi câu chạy xong được lưu vào recorded/
  python3 local.py                   # không cần Kaggle hay mạng: phát lại các câu đã lưu

Khi phát lại, trang ghi rõ "Recorded results"; kết quả, thời gian và thứ tự các bước đúng như lúc chạy thật.
"""
import argparse, hashlib, json, re, socket, threading, time, urllib.error, urllib.parse, urllib.request, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETTINGS = ("rerank", "cands", "weight", "paraphrase", "core", "hide_copies", "balance")


class Fail(Exception):
    def __init__(self, code, msg):
        super().__init__(msg); self.code, self.msg = code, msg


class Offline(Exception):
    pass


# Một số nhà mạng không phân giải được tên miền của link tạm: khi đó hỏi thẳng 1.1.1.1 và 8.8.8.8 qua HTTPS.
TUNNELS, FORCE, _lookup = (".trycloudflare.com", ".gradio.live"), set(), socket.getaddrinfo


def resolve(host):
    for url in ("https://1.1.1.1/dns-query", "https://8.8.8.8/resolve"):
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{url}?name={host}&type=A", headers={"Accept": "application/dns-json"}), timeout=8) as f:
                ip = [a["data"] for a in json.loads(f.read()).get("Answer", []) if a["type"] == 1]
            if ip:
                return ip[0]
        except (OSError, ValueError):
            pass


def lookup(host, *a, **k):
    if isinstance(host, str) and host.endswith(TUNNELS):
        try:
            if host not in FORCE:
                return _lookup(host, *a, **k)
        except socket.gaierror:
            pass
        ip = resolve(host)
        if ip:
            return _lookup(ip, *a, **k)
    return _lookup(host, *a, **k)


class Bridge:
    def __init__(self, remote, store):
        self.remotes = [x.rstrip("/") for x in ([remote] if isinstance(remote, str) else remote or [])]; self.why = {}
        self.remote, self.dir = (self.remotes or [""])[0], Path(store); self.sent, self.jobs, self.lock = {}, {}, threading.Lock()
        for d in ("img", "ref", "job"):
            (self.dir / d).mkdir(parents=True, exist_ok=True)

    def call(self, path, data=None, kind="application/json", timeout=60):
        if not self.remote:
            raise Offline
        r = urllib.request.Request(self.remote + path, data=data, headers={"Content-Type": kind, "User-Agent": "Mozilla/5.0 CIR-Studio-local"})
        try:
            with urllib.request.urlopen(r, timeout=timeout) as f:
                return f.read()
        except urllib.error.HTTPError as e:
            if e.code >= 500 or "json" not in e.headers.get("Content-Type", ""):
                self.why[self.remote] = f"link không còn nối tới Kaggle (mã {e.code})"; raise Offline
            d = json.loads(e.read()).get("detail"); raise Fail(e.code, d if isinstance(d, str) else "Request failed")
        except (urllib.error.URLError, OSError) as e:
            host = urllib.parse.urlparse(self.remote).hostname or ""
            if host.endswith(TUNNELS) and host not in FORCE:       # có thể nhà mạng trả về địa chỉ sai: thử lại với địa chỉ hỏi qua HTTPS
                FORCE.add(host); return self.call(path, data, kind, timeout)
            self.why[self.remote] = str(getattr(e, "reason", e)); raise Offline

    @staticmethod
    def write(p, b):
        t = p.with_name(p.name + f".{uuid.uuid4().hex}.tmp"); t.write_bytes(b); t.replace(p)

    def status(self):
        f = self.dir / "status.json"; rec = [json.loads(p.read_text("utf8"))["query"] for p in sorted((self.dir / "job").glob("*.json"), key=lambda p: p.stat().st_mtime)]
        s = None
        for x in [self.remote] + [x for x in self.remotes if x != self.remote]:
            self.remote = x
            try:
                s = json.loads(self.call("/api/status", timeout=10)); self.write(f, json.dumps(s).encode()); break
            except (Offline, Fail, ValueError):
                pass
        if s is None:
            if not (f.exists() and rec):
                raise Fail(503, "Cannot reach the Kaggle server, and nothing has been recorded yet")
            s = json.loads(f.read_text("utf8")); s["mode"] = "recorded" if s["mode"] == "live" else s["mode"]
        return dict(s, recorded=rec)

    def image(self, gid, w):
        if not re.fullmatch(r"[\w.-]{1,128}", gid) or gid.startswith("."):
            raise Fail(404, "Not found")
        p = self.dir / "img" / f"{gid}_{w}.jpg"
        if not p.exists():
            try:
                self.write(p, self.call(f"/img/{urllib.parse.quote(gid)}?w={w}"))
            except Offline:
                raise Fail(404, "Image was not recorded")
        return p.read_bytes()

    def add_ref(self, data):
        k = hashlib.sha256(data).hexdigest()[:32]; self.write(self.dir / "ref" / k, data)
        try:
            self.upload(k)
        except Offline:
            pass
        except Fail:
            (self.dir / "ref" / k).unlink(missing_ok=True); raise
        return {"id": k}

    def ref_file(self, k):
        p = self.dir / "ref" / str(k)
        if not re.fullmatch(r"[0-9a-f]{32}", str(k)) or not p.exists():
            raise Fail(404, "Reference image expired, please add it again")
        return p

    def upload(self, k):
        self.sent[k] = json.loads(self.call("/api/refs", self.ref_file(k).read_bytes(), "application/octet-stream"))["id"]

    def search(self, body):
        q = {"text": str(body.get("text", "")).strip(), "refs": [{"gallery": r["gallery"]} if r.get("gallery") else {"upload": r.get("upload")} for r in body.get("refs", [])], **{k: body[k] for k in SETTINGS if k in body}}
        key = hashlib.sha256(json.dumps(q, sort_keys=True).encode()).hexdigest()[:24]; f = self.dir / "job" / f"{key}.json"; jid = uuid.uuid4().hex
        try:
            for go in (0, 1):       # Kaggle khởi động lại thì ảnh gốc đã gửi không còn: gửi lại một lần
                try:
                    refs = []
                    for r in q["refs"]:
                        if "upload" in r and (go or r["upload"] not in self.sent):
                            self.upload(r["upload"])
                        refs.append(r if "gallery" in r else {"upload": self.sent[r["upload"]]})
                    first = json.loads(self.call("/api/search", json.dumps(dict(q, refs=refs, session=str(body.get("session", ""))[:64])).encode(), timeout=120)); break
                except Fail as e:
                    if go or e.code != 404:
                        raise
            job = {"t0": time.time(), "frames": [[0.0, first]]}; job["th"] = threading.Thread(target=self.follow, args=(job, first, q, f), daemon=True); job["th"].start()
        except Offline:
            if not f.exists():
                raise Fail(404, "This query was not recorded. Pick a recorded one, or connect to Kaggle.")
            d = json.loads(f.read_text("utf8")); time.sleep(d["wait"]); job = {"t0": time.time(), "frames": d["frames"]}
        with self.lock:
            self.jobs[jid] = job
            while len(self.jobs) > 200:
                self.jobs.pop(next(iter(self.jobs)))
        return self.view(jid)

    def follow(self, job, v, q, f):
        """Theo dõi câu trên Kaggle, ghi lại từng thay đổi kèm thời điểm."""
        rid, wait, fails = v["id"], sum(v["ms"].get(k, 0) for k in ("encode", "copies", "search")) / 1000, 0
        while not v["done"]:
            time.sleep(0.3)
            try:
                n = json.loads(self.call(f"/api/jobs/{rid}", timeout=20)); fails = 0
            except (Offline, Fail):
                fails += 1
                if fails < 8:
                    continue
                n = dict(v, done=True, doing=None, error="Lost the connection to Kaggle; showing the last good result.")
            if n != v:
                v = n; job["frames"].append([time.time() - job["t0"], v])
        if v["error"]:
            return
        self.write(f, json.dumps({"query": q, "wait": wait, "frames": job["frames"]}).encode())
        try:
            self.status()
        except Fail:
            pass
        for x in v["items"] + [{"id": r["gallery"]} for r in q["refs"] if "gallery" in r]:
            try:
                self.image(x["id"], 320)
            except Fail:
                pass
        print(f"Đã lưu: {q['text'] or '(chỉ ảnh)'}", flush=True)

    def view(self, jid):
        if jid not in self.jobs:
            raise Fail(404, "Not found")
        j = self.jobs[jid]; t = time.time() - j["t0"]; return dict([v for s, v in list(j["frames"]) if s <= t][-1], id=jid)


def handler(b):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def out(self, data, kind="application/json", code=200, cache=False):
            data = data if isinstance(data, bytes) else json.dumps(data).encode(); self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "max-age=3600" if cache else "no-store"); self.end_headers(); self.wfile.write(data)

        def run(self, fn):
            try:
                fn()
            except Fail as e:
                self.out({"detail": e.msg}, code=e.code)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                print("Lỗi:", repr(e), flush=True); self.out({"detail": "Local server error"}, code=500)

        def do_GET(self):
            u = urllib.parse.urlparse(self.path); p = urllib.parse.unquote(u.path)

            def go():
                if p in ("/", "/index.html"):
                    self.out((HERE / "static" / "index.html").read_bytes(), "text/html; charset=utf-8")
                elif p == "/api/status":
                    self.out(b.status())
                elif p.startswith("/api/jobs/"):
                    self.out(b.view(p[10:]))
                elif p.startswith("/img/"):
                    w = urllib.parse.parse_qs(u.query).get("w", ["320"])[0]; self.out(b.image(p[5:], int(w) if w.isdigit() else 320), "image/jpeg", cache=True)
                elif p.startswith("/ref/"):
                    self.out(b.ref_file(p[5:]).read_bytes(), "application/octet-stream", cache=True)
                else:
                    raise Fail(404, "Not found")
            self.run(go)

        def do_POST(self):
            def go():
                n = int(self.headers.get("Content-Length") or 0)
                if n > 15 * 2**20:
                    self.close_connection = True; raise Fail(413, "Image is larger than 15 MB")
                data = self.rfile.read(n)
                if self.path == "/api/refs":
                    self.out(b.add_ref(data))
                elif self.path == "/api/search":
                    self.out(b.search(json.loads(data)))
                else:
                    raise Fail(404, "Not found")
            self.run(go)
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("remote", nargs="*", help="các link do notebook 21_demo in ra; bỏ trống để phát lại"); ap.add_argument("--port", type=int, default=8000); ap.add_argument("--store", default=str(HERE / "recorded")); a = ap.parse_args()
    if not all(re.match(r"https?://", x) for x in a.remote):
        ap.error("link phải bắt đầu bằng https://")
    socket.getaddrinfo = lookup; b = Bridge(a.remote, a.store)
    try:
        s = b.status(); print({"live": "Đã nối với Kaggle:", "recorded": "KHÔNG NỐI ĐƯỢC KAGGLE, phát lại câu đã lưu." if a.remote else "Phát lại câu đã lưu."}.get(s["mode"], "Dữ liệu mẫu:"), s["gpu"], "| đã lưu", len(s["recorded"]), "câu")
    except Fail:
        print("CHƯA CÓ KẾT NỐI và chưa lưu câu nào. Kiểm tra Cell 6 trên Kaggle còn chạy và link còn đúng.")
    for x, w in b.why.items():
        print("  không vào được", x, "|", w)
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", a.port), handler(b))
    except OSError:
        ap.error(f"cổng {a.port} đang bận, thử --port {a.port + 1}")
    print(f"Mở http://localhost:{a.port}   (Ctrl+C để dừng)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng")


if __name__ == "__main__":
    main()
