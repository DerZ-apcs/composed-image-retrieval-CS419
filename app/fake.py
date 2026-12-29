"""Engine giả để sửa giao diện không cần GPU: ảnh và thứ hạng đều là số ngẫu nhiên. Trang luôn hiện nhãn "Sample data"."""
import tempfile, time, zlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


class FakeEngine:
    mode, gpu, shared, core = "sample", "none", True, True

    def __init__(self, n=400, delay=0.05):
        self.images, self.delay = Path(tempfile.mkdtemp()), delay; self.ids = [f"sample{i:04d}" for i in range(n)]; self.pos = {x: i for i, x in enumerate(self.ids)}
        for i, x in enumerate(self.ids):
            r = np.random.default_rng(i); im = Image.new("RGB", (240, 240 + i % 3 * 40), tuple(r.integers(90, 240, 3).tolist())); d = ImageDraw.Draw(im)
            a, b = r.integers(20, 110, 2).tolist(); d.ellipse([a, b, a + 90, b + 90], fill=tuple(r.integers(0, 255, 3).tolist())); im.save(self.images / f"{x}.jpg")

    def path(self, i):
        return self.images / f"{self.ids[i]}.jpg"

    def _rank(self, key, hide):
        r = np.random.default_rng(zlib.crc32(key.encode())); p = [i for i in r.permutation(len(self.ids)) if i not in hide][:100]
        return np.array(p), np.linspace(0.62, 0.41, len(p))

    def stage1(self, o, st):
        time.sleep(self.delay * 6); st["ms"].update(encode=540.0, copies=0.0, search=31.0); st["hide"] = set(o["own"])
        return self._rank(o["text"] + str(o["balance"]), st["hide"])

    def paraphrase(self, o, st):
        time.sleep(self.delay * 10); st["rewrites"] = [f"{o['text']} (rewrite {i})" for i in (1, 2, 3)]; st["ms"]["paraphrase"] = 2000.0
        return self._rank(o["text"] + str(o["balance"]), st["hide"])

    def rerank(self, idx, score, o, step):
        k = o["cands"]
        for _ in range(2 * k):
            time.sleep(self.delay / 2); step(1)
        s = np.sort(np.random.default_rng(k).normal(size=k))[::-1]; return np.random.default_rng(1).permutation(idx[:k]), s

    def core_rerank(self, idx, score, o, step):
        for _ in idx:
            time.sleep(self.delay / 2); step(1)
        return np.random.default_rng(2).permutation(idx), score

    def memory_gb(self):
        return []
