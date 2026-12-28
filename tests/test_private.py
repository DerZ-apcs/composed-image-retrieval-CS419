"""Kiểm tra logic chia sẻ điểm và trộn của cir.private, không cần GPU."""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cir.private import config as C
from cir.private import rerank
from scripts.build_para_neighbors import neighbors


def tiny():
    rng = np.random.default_rng(0); idx = np.stack([rng.permutation(60)[:50] for _ in range(6)]); idx[1] = rng.permutation(idx[0]); idx[2] = rng.permutation(idx[0])
    nb = [[(1, .5), (2, .5)], [(0, .5)], [(0, .5)], [], [], []]
    return idx, SimpleNamespace(n_q=6, groups=[np.array([0, 1, 2]), np.array([3]), np.array([4]), np.array([5])], nb=nb, multi=np.array([0, 0, 0, 0, 0, 1], bool))


def test_plan_scores_each_new_image_once_per_group():
    idx, d = tiny(); todo = rerank.plan(idx, 15, 25, d, 2)
    for g in d.groups:
        new = set(idx[g, :25].ravel()) - set(idx[g, :15].ravel())
        assert sorted(int(idx[i, c]) for i in g for c in np.where(todo[i])[0]) == sorted(int(x) for x in new)


def test_share_fills_all_and_keeps_own_scores():
    idx, d = tiny(); true = np.sin(idx[:, :25] * 1.7); x = np.full((6, 25), np.nan); x[:, :15] = true[:, :15]; t = rerank.plan(idx, 15, 25, d, 2); x[t] = true[t]
    out = rerank.share(x, idx, d); seen = ~np.isnan(x)
    assert np.isfinite(out).all() and np.array_equal(out[seen], x[seen])


def test_merge_core_only_reorders_head():
    idx, d = tiny(); blend = -np.sort(-np.random.default_rng(1).random(idx.shape), 1); out = rerank.merge_core(idx, blend, np.random.default_rng(2).random((6, C.CORE_M)), d)
    assert np.array_equal(out[:, C.CORE_M:], idx[:, C.CORE_M:50]) and all(set(a) == set(b) for a, b in zip(out, idx[:, :50]))
    assert np.array_equal(rerank.merge_core(idx, blend, np.zeros((6, C.CORE_M)), d, 0.0), idx[:, :50])


def test_neighbors():
    top = np.arange(20)[None].repeat(3, 0); top[2] += 100; i, j, w = neighbors(top)
    assert set(zip(i.tolist(), j.tolist())) == {(0, 1), (1, 0)} and np.allclose(w, 1)
    assert len(neighbors(top, ids=np.array([1, 9, 10]))[0]) == 0      # số trong input_id cách xa thì không ghép
