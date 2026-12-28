"""Stage 2 (hai judge chấm sâu) và Stage 3 (Core-Reranker chấm lại các ảnh đầu)."""
import numpy as np
from . import config as C
from .common import n_shards, score_pairs, zscore

JUDGES = ("rrA", "rrB")


def plan(idx, k0, k1, data, n):
    """Mỗi ảnh mới của một nhóm được chấm đúng một lần, bằng câu phủ được nhiều ảnh mới nhất."""
    load, todo = [0] * n, np.zeros((data.n_q, k1), bool)
    for g in data.groups:
        rem = set(idx[g, :k1].ravel().tolist()) - set(idx[g, :k0].ravel().tolist())
        col = {i: {x: c for c, x in enumerate(idx[i, :k1].tolist())} for i in g}
        while rem:
            i = max(g, key=lambda i: (len(rem & col[i].keys()), -load[i % n])); take = rem & col[i].keys()
            load[i % n] += len(take); rem -= take
            for x in take:
                todo[i, col[i][x]] = True
    return todo


def share(x, idx, data):
    """Điền điểm còn thiếu từ các câu cùng nhóm, cân lại thang điểm theo những ảnh cả hai câu đã chấm."""
    k = x.shape[1]; out = x.copy()
    own = [{g: v for g, v in zip(idx[i, :k].tolist(), x[i].tolist()) if v == v} for i in range(data.n_q)]
    for g in data.groups:
        for i in g:
            miss = np.where(np.isnan(x[i]))[0]; cal = {}
            if not len(miss):
                continue
            for j in g:
                if j == i:
                    continue
                both = [y for y in own[i] if y in own[j]]
                if len(both) < 3:
                    cal[j] = (0.0, 1.0, 0.1); continue
                a, b = np.array([own[i][y] for y in both]), np.array([own[j][y] for y in both])
                s = float(np.clip(a.std() / max(b.std(), 1e-6), 0.5, 2)) if len(both) >= 6 else 1.0
                cal[j] = (a.mean() - s * b.mean(), s, len(both))
            for c in miss:
                y = int(idx[i, c]); v = [(o + s * own[j][y], w) for j, (o, s, w) in cal.items() if y in own[j]]
                if v:
                    out[i, c] = sum(a * w for a, w in v) / sum(w for _, w in v)
    assert not np.isnan(out).any()
    return out


def smooth(z, idx, data):
    """Trung bình điểm của cùng một ảnh giữa các câu cùng ý."""
    k = z.shape[1]; maps = [dict(zip(idx[i, :k].tolist(), z[i].tolist())) for i in range(data.n_q)]; out = z.copy()
    for i in range(data.n_q):
        for p, g in enumerate(idx[i, :k].tolist()):
            num, den = z[i, p], 1.0
            for j, w in data.nb[i]:
                v = maps[j].get(g)
                if v is not None:
                    num += C.SMOOTH * w * v; den += C.SMOOTH * w
            out[i, p] = num / den
    return out


def judge_scores(name, idx, data, work, depth, deadline=0):
    n = n_shards(); full = np.full((data.n_q, depth), np.nan)
    full[:, :C.FIRST_K] = score_pairs(f"first_{name}", name, idx[:, :C.FIRST_K], np.full((data.n_q, C.FIRST_K), np.nan), data, work, deadline=deadline)
    k0 = C.FIRST_K
    for k1 in [k for k in C.DEPTH_STEPS if k <= depth]:
        todo = plan(idx, k0, k1, data, n)
        x = score_pairs(f"deep{k1}_{name}", name, idx[:, :k1], np.where(todo, np.nan, C.SKIP), data, work, deadline=deadline)
        full[:, :k1][todo] = x[todo]; k0 = k1
    return share(full, idx, data)


def base_ranking(idx, score, judges, data):
    """Trộn Stage 1 với hai judge. Trả về (thứ hạng, điểm trộn)."""
    k = judges["rrA"].shape[1]; z1 = zscore(score[:, :k].astype(np.float64))
    zj = zscore(sum(smooth(zscore(judges[n]), idx, data) for n in JUDGES))
    w = np.where(data.multi, C.W_JUDGE_MULTI, C.W_JUDGE)[:, None]
    s = (1 - w) * z1 + w * zj; o = np.argsort(-s, 1, kind="stable")
    return np.take_along_axis(idx[:, :k], o, 1), np.take_along_axis(s, o, 1)


def core_scores(order, data, work, deadline=0):
    """Mỗi nhóm lấy tối đa CORE_REPS câu diễn đạt khác nhau, mỗi câu chấm hợp các ảnh đầu của cả nhóm."""
    deg = np.array([sum(w for _, w in nb) for nb in data.nb]); reps = [[] for _ in range(C.CORE_REPS)]; cand = {}
    for g in data.groups:
        cand[data.fam[g[0]]] = sorted({int(x) for x in order[g, :C.CORE_M].ravel()}); seen, picked = set(), []
        for i in sorted(g, key=lambda i: (-deg[i], i)):
            t = str(data.q.instruction[i]).strip().lower()
            if t not in seen:
                seen.add(t); picked.append(int(i))
            if len(picked) == C.CORE_REPS:
                break
        for r, i in enumerate(picked):
            reps[r].append(i)
    val = {}
    for r, rows in enumerate(reps):
        width = max(len(cand[data.fam[i]]) for i in rows); top = np.zeros((len(rows), width), np.int64); seed = np.full((len(rows), width), C.SKIP)
        for a, i in enumerate(rows):
            c = cand[data.fam[i]]; top[a, :len(c)] = c; seed[a, :len(c)] = np.nan
        name = f"core_k{order.shape[1]}_m{C.CORE_M}_rep{r}"; qcsv = work / f"{name}_queries.csv"; data.q.iloc[rows].to_csv(qcsv, index=False)
        x = score_pairs(name, "core", top, seed, data, work, queries_csv=qcsv, deadline=deadline)
        for a, i in enumerate(rows):
            c = cand[data.fam[i]]; v = x[a, :len(c)].astype(np.float64); v = (v - v.mean()) / max(v.std(), 1e-6)
            for g_, s_ in zip(c, v):
                val.setdefault((data.fam[i], g_), []).append(s_)
    return np.array([[np.mean(val[data.fam[i], int(x)]) for x in order[i, :C.CORE_M]] for i in range(data.n_q)])


def merge_core(order, blend, core, data, w=C.W_CORE):
    m = C.CORE_M; u = np.where(data.multi, w * C.W_JUDGE_MULTI / C.W_JUDGE, w)[:, None]
    s = (1 - u) * zscore(blend[:, :m]) + u * zscore(core); out = order[:, :50].copy()
    out[:, :m] = np.take_along_axis(order[:, :m], np.argsort(-s, 1, kind="stable"), 1)
    return out
