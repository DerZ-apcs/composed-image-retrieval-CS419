# delta.py — biểu diễn 1 model đích = Qwen3-VL-Embedding-2B + phần chênh lệch hạng thấp (dùng chung backbone, không nạp thêm 2.1B)
import argparse, json, math, torch
from transformers import AutoModel, AutoModelForImageTextToText, AutoTokenizer
ap = argparse.ArgumentParser(); ap.add_argument("--target"); ap.add_argument("--out"); ap.add_argument("--base", default="Qwen/Qwen3-VL-Embedding-2B")
ap.add_argument("--ranks", default="64,128,256,512"); ap.add_argument("--keep", type=float, default=0.995); a = ap.parse_args()
RANKS = [int(x) for x in a.ranks.split(",")]; dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_grad_enabled(False); b = AutoModel.from_pretrained(a.base, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
t = AutoModelForImageTextToText.from_pretrained(a.target, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
tok = AutoTokenizer.from_pretrained(a.target); V = tok.get_vocab(); H = t.get_output_embeddings().weight
head = (H[V["yes"]].float() - H[V["no"]].float()).clone()
SB, ST = b.state_dict(), t.model.state_dict()
assert set(SB) == set(ST), ("Tên tensor lệch", sorted(set(SB) ^ set(ST))[:6])
def noise(W):   # năng lượng sai số làm tròn bf16 (8 bit có nghĩa)
    W = W.abs().clamp(min=1e-30); return float((torch.exp2(torch.floor(torch.log2(W)) - 7) ** 2 / 12).sum())
D, stat, n_par = {}, [], head.numel()
for k in SB:
    if not SB[k].is_floating_point(): continue
    assert SB[k].shape == ST[k].shape, k
    if torch.equal(SB[k], ST[k]): continue
    B, T = SB[k].to(dev).float(), ST[k].to(dev).float(); d = T - B; e = float((d ** 2).sum())
    if d.ndim != 2 or min(d.shape) <= 64: D[k] = ("full", d.half().cpu()); n_par += d.numel(); stat.append((k, "full", 1.0, e)); continue
    sig = max(e - noise(T) - noise(B), 1e-3 * e); done = False   # phần chênh lệch thật, trừ nhiễu làm tròn
    for r in RANKS:
        if r * sum(d.shape) >= d.numel(): break
        torch.manual_seed(0); U, S, Vh = torch.svd_lowrank(d, q=min(r + 16, min(d.shape)), niter=4)
        got = float((S[:r] ** 2).sum()) / sig
        if got >= a.keep or r == RANKS[-1]:
            s = S[:r].sqrt(); D[k] = ("lr", (U[:, :r] * s).half().cpu(), (Vh[:, :r] * s).T.half().cpu())
            n_par += r * sum(d.shape); stat.append((k, r, min(got, 1.0), e)); done = True; break
    if not done: D[k] = ("full", d.half().cpu()); n_par += d.numel(); stat.append((k, "full", 1.0, e))
torch.save({"head": head, "delta": D, "target": a.target, "params": n_par}, a.out)
from collections import Counter
print(f"[delta] {a.target}: {len(D)}/{len(SB)} tensor khác backbone | hạng: {dict(Counter(str(x[1]) for x in stat))}")
if stat: print(f"[delta] giữ được tối thiểu {min(x[2] for x in stat)*100:.1f}% phần chênh lệch (tensor tệ nhất: {min(stat, key=lambda x: x[2])[0]})")
print(f"[delta] tham số thêm = {n_par/1e6:.1f}M | backbone = {sum(p.numel() for p in b.parameters())/1e9:.3f}B", flush=True)
json.dump({"params": n_par, "base_params": sum(p.numel() for p in b.parameters()), "min_keep": min([x[2] for x in stat] or [1.0])}, open(a.out + ".json", "w"))
