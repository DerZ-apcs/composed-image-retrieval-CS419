import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_submission as ms


class Fake:
    def __init__(self, q, g, qids, gids):
        self._r = (q, g, qids, gids, None)
    def has_split(self, s): return True
    def pinpoint(self): return self._r


def test_member_missing_gallery_items(tmp_path):
    rng = np.random.default_rng(0)
    g = rng.normal(size=(10, 8)).astype("float32"); q = rng.normal(size=(3, 8)).astype("float32")
    gids = [f"sig{i}" for i in range(10)]; qids = ["query_00001", "query_00002", "query_00003"]
    a = Fake(q, g, qids, gids)
    b = Fake(q, g[:8], qids, gids[:8])   # thiếu 2 ảnh
    ms.make_pinpoint({"a": a, "b": b}, {"a": 0.5, "b": 0.5}, 0.0, None, tmp_path, 5)
    res = json.loads((tmp_path / "pinpoint" / "pinpoint_results.json").read_text())
    assert len(res) == 3 and all(len(v["retrieved_items"]) == 5 for v in res.values())
