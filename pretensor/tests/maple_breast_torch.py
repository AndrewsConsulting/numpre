"""PyTorch twin of pretensor/examples/maple_breast.rs (same method, same settings).

    python3 pretensor/tests/maple_breast_torch.py ~/.medmnist/breastmnist_128.npz --json out.json

Stage 1: small CNN scores every tile; trained with image labels via MIL
(mean of the top-k tile logits). Stage 2: small CNN on the 3 best spread-out
tiles + a low-resolution overview. Class-weighted loss, left-right flips,
best epoch by validation AUC, decision threshold chosen on validation.
For research and education only; not a diagnostic tool.
"""
import argparse
import json
import os
import resource
import sys
import time


def peak_mb():
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v / 1e6 if sys.platform == "darwin" else v / 1e3


import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def roc_auc(scores, positive):
    scores, positive = np.asarray(scores, np.float64), np.asarray(positive, bool)
    n_pos, n_neg = positive.sum(), (~positive).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(s))
    r[order] = ranks
    return float((r[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def at_threshold(scores, positive, thr):
    scores, positive = np.asarray(scores), np.asarray(positive, bool)
    pred = scores >= thr
    tp, fn = (pred & positive).sum(), (~pred & positive).sum()
    tn, fp = (~pred & ~positive).sum(), (pred & ~positive).sum()
    return tp / max(tp + fn, 1), tn / max(tn + fp, 1), (tp + tn) / max(len(scores), 1)


def choose_threshold(scores, positive, min_sens):
    best = (-np.inf, 0.5)
    cands = np.unique(np.asarray(scores, np.float32))
    for t in cands:
        se, sp, _ = at_threshold(scores, positive, t)
        if se + 1e-12 < min_sens:
            continue
        if se + sp - 1 > best[0]:
            best = (se + sp - 1, float(t))
    return best[1] if best[0] > -np.inf else float(cands[0])


def small_cnn(c, side):
    s = side // 4
    return nn.Sequential(nn.Conv2d(c, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Flatten(), nn.Linear(32 * s * s, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--tile", type=int, default=32)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--epochs1", type=int, default=20)
    ap.add_argument("--epochs2", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--positive", type=int, default=0)
    ap.add_argument("--min-sens", type=float, default=0.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--reports", type=int, default=10)
    ap.add_argument("--json")
    ap.add_argument("--out-dir", default=".")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    torch.set_num_threads(a.threads)
    T, S, K, POS = a.tile, a.stride, a.k, a.positive

    t0 = time.perf_counter()
    d = np.load(os.path.expanduser(a.npz))

    def split(sp):
        x = d[f"{sp}_images"].astype(np.float32) / 255.0
        x = x[:, None] if x.ndim == 3 else x.transpose(0, 3, 1, 2)
        return torch.from_numpy(np.ascontiguousarray((x - 0.5) / 0.5)), d[f"{sp}_labels"].reshape(-1).astype(np.int64)

    (xtr, ytr), (xva, yva), (xte, yte) = split("train"), split("val"), split("test")
    load_s = time.perf_counter() - t0
    rss_after_load = peak_mb()
    n, c, h, w = xtr.shape
    cnt = np.bincount(ytr, minlength=2)
    weights = torch.tensor(len(ytr) / (2 * np.maximum(cnt, 1)), dtype=torch.float32)
    pos = [(y, x) for y in range(0, h - T + 1, S) for x in range(0, w - T + 1, S)]  # same order as Rust
    nt = len(pos)

    def tiles(x):  # [B,C,H,W] -> [B*T, C, tile, tile]
        u = x.unfold(2, T, S).unfold(3, T, S)  # B,C,ny,nx,T,T
        return u.permute(0, 2, 3, 1, 4, 5).reshape(-1, c, T, T)

    def mil(logits, b):
        lg = logits.view(b, nt, 2)
        score = lg[..., POS] - lg[..., 1 - POS]
        idx = score.topk(K, dim=1).indices
        return lg.gather(1, idx[..., None].expand(-1, -1, 2)).mean(1)

    m1 = small_cnn(c, T)
    opt1 = torch.optim.Adam(m1.parameters(), lr=a.lr)

    def stage1_scores(x):
        m1.eval()
        img_p, tile_p = [], []
        with torch.no_grad():
            for i in range(0, len(x), 32):
                xb = x[i:i + 32]
                lg = m1(tiles(xb))
                img_p.append(torch.softmax(mil(lg, len(xb)), 1)[:, POS])
                tile_p.append(torch.softmax(lg, 1)[:, POS].view(len(xb), nt))
        m1.train()
        return torch.cat(img_p).numpy(), torch.cat(tile_p).numpy()

    best1 = (-1.0, 0, None)
    t1 = time.perf_counter()
    for ep in range(1, a.epochs1 + 1):
        order = rng.permutation(len(xtr))
        for i in range(0, len(order), a.batch):
            idx = order[i:i + a.batch]
            xb = xtr[idx].clone()
            flip = torch.from_numpy(rng.random(len(idx)) < 0.5)
            xb[flip] = xb[flip].flip(-1)
            loss = F.cross_entropy(mil(m1(tiles(xb)), len(idx)), torch.from_numpy(ytr[idx]), weight=weights)
            opt1.zero_grad()
            loss.backward()
            opt1.step()
        auc = roc_auc(stage1_scores(xva)[0], yva == POS)
        if auc > best1[0]:
            best1 = (auc, ep, {k_: v.clone() for k_, v in m1.state_dict().items()})
    stage1_s = time.perf_counter() - t1
    m1.load_state_dict(best1[2])

    def select(scores):
        order = np.argsort(-scores, kind="stable")
        chosen = []
        for i in order:
            ok = all(max(0, T - abs(pos[i][0] - pos[j][0])) * max(0, T - abs(pos[i][1] - pos[j][1])) / (T * T) <= 0.25 for j in chosen)
            if ok:
                chosen.append(int(i))
            if len(chosen) == 3:
                break
        while len(chosen) < 3:
            chosen.append(int(order[len(chosen)]))
        return chosen

    def stage2_inputs(x, tile_scores):
        overview = F.avg_pool2d(x, h // T)
        out = torch.empty(len(x), 4 * c, T, T)
        sels = []
        for i in range(len(x)):
            sel = select(tile_scores[i])
            for s_, ti in enumerate(sel):
                y0, x0 = pos[ti]
                out[i, s_ * c:(s_ + 1) * c] = x[i, :, y0:y0 + T, x0:x0 + T]
            out[i, 3 * c:] = overview[i]
            sels.append(sel)
        return out, sels

    vp1, va_t = stage1_scores(xva)
    tp1, te_t = stage1_scores(xte)
    _, tr_t = stage1_scores(xtr)
    x2tr, _ = stage2_inputs(xtr, tr_t)
    x2va, _ = stage2_inputs(xva, va_t)
    x2te, sel_te = stage2_inputs(xte, te_t)

    m2 = small_cnn(4 * c, T)
    opt2 = torch.optim.Adam(m2.parameters(), lr=a.lr)

    def predict2(x):
        m2.eval()
        with torch.no_grad():
            p = torch.cat([torch.softmax(m2(x[i:i + 128]), 1)[:, POS] for i in range(0, len(x), 128)])
        m2.train()
        return p.numpy()

    best2 = (-1.0, 0, None)
    t2 = time.perf_counter()
    for ep in range(1, a.epochs2 + 1):
        order = rng.permutation(len(x2tr))
        for i in range(0, len(order), a.batch):
            idx = order[i:i + a.batch]
            loss = F.cross_entropy(m2(x2tr[idx]), torch.from_numpy(ytr[idx]), weight=weights)
            opt2.zero_grad()
            loss.backward()
            opt2.step()
        auc = roc_auc(predict2(x2va), yva == POS)
        if auc > best2[0]:
            best2 = (auc, ep, {k_: v.clone() for k_, v in m2.state_dict().items()})
    stage2_s = time.perf_counter() - t2
    m2.load_state_dict(best2[2])

    vp2 = predict2(x2va)
    thr1 = choose_threshold(vp1, yva == POS, a.min_sens)
    thr2 = choose_threshold(vp2, yva == POS, a.min_sens)
    tp2 = predict2(x2te)
    yt = yte == POS
    auc1, auc2 = roc_auc(tp1, yt), roc_auc(tp2, yt)
    se1, sp1, ac1 = at_threshold(tp1, yt, thr1)
    se2, sp2, ac2 = at_threshold(tp2, yt, thr2)

    ti = time.perf_counter()
    _, tt = stage1_scores(xte)
    xi, _ = stage2_inputs(xte, tt)
    predict2(xi)
    infer_ms = (time.perf_counter() - ti) * 1e3

    name = os.path.splitext(os.path.basename(a.npz))[0]
    os.makedirs(a.out_dir, exist_ok=True)
    rep = ["MAPLE-style breast pipeline (PyTorch) - sample structured reports (research only, not diagnostic)\n"]
    for i in range(min(a.reports, len(yte))):
        p = tp2[i]
        call = "SUSPICIOUS - refer for radiologist review" if p >= thr2 else "Low suspicion"
        rep.append(f"Case {i}: probability of class {POS} = {p:.3f} (threshold {thr2:.3f}) -> {call}")
        for r, t_ in enumerate(sel_te[i]):
            y0, x0 = pos[t_]
            rep.append(f"  region {r + 1}: x {x0}-{x0 + T}, y {y0}-{y0 + T}, tile score {te_t[i][t_]:.3f}")
        rep.append(f"  ground truth: class {yte[i]}\n")
    open(os.path.join(a.out_dir, f"{name}_pytorch_reports.txt"), "w").write("\n".join(rep) + "\n")

    res = dict(lib="pytorch", dataset=name, positive=POS, tile=T, stride=S, k=K, epochs1=a.epochs1, epochs2=a.epochs2,
               batch=a.batch, lr=a.lr, seed=a.seed, threads=a.threads, torch=torch.__version__,
               stage1_val_auc=best1[0], stage2_val_auc=best2[0], stage1_test_auc=auc1, stage2_test_auc=auc2,
               thr1=thr1, thr2=thr2, stage1_sens=float(se1), stage1_spec=float(sp1), stage1_acc=float(ac1),
               stage2_sens=float(se2), stage2_spec=float(sp2), stage2_acc=float(ac2),
               stage1_train_s=stage1_s, stage2_train_s=stage2_s, infer_ms_per_image=infer_ms / len(yte),
               peak_rss_mb=peak_mb(), rss_after_load_mb=rss_after_load, load_s=load_s, n_test=int(len(yte)))
    print(json.dumps(res))
    if a.json:
        json.dump(res, open(a.json, "w"))


if __name__ == "__main__":
    main()
