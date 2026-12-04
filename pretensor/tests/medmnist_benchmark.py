"""MedMNIST benchmark: pretensor (Rust) vs PyTorch, same model and settings.

    pip3 install torch numpy
    python3 pretensor/tests/medmnist_benchmark.py pneumoniamnist breastmnist

Datasets are downloaded by pretensor itself (Rust, from MedMNIST's official
Zenodo record into ~/.medmnist); Python is only needed to run PyTorch.
You can also pass paths to existing .npz files.

Both libraries train the same CNN (conv32-pool-conv64-pool-fc128-fc) with Adam,
the same batch size, learning rate, epochs and thread count. Both keep the
epoch with the best validation AUC and evaluate it once on the official test
split. Results go to the terminal and to benchmarks/medmnist-<date>/results.csv.
For research and education only; not a diagnostic tool.
"""
import argparse
import csv
import datetime
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def roc_auc(scores, positive):
    """Mann-Whitney AUC with tied ranks averaged (same definition as pretensor)."""
    scores, positive = np.asarray(scores, dtype=np.float64), np.asarray(positive, dtype=bool)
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


def report(probs, labels, k):
    pred = probs.argmax(1)
    conf = np.zeros((k, k), dtype=int)
    for t, p in zip(labels, pred):
        conf[t, p] += 1
    sens, spec = [], []
    n = len(labels)
    for c in range(k):
        tp = conf[c, c]
        fn = conf[c].sum() - tp
        fp = conf[:, c].sum() - tp
        tn = n - tp - fn - fp
        sens.append(tp / (tp + fn) if tp + fn else float("nan"))
        spec.append(tn / (tn + fp) if tn + fp else float("nan"))
    if k == 2:
        auc = roc_auc(probs[:, 1], labels == 1)
    else:
        aucs = [roc_auc(probs[:, c], labels == c) for c in range(k)]
        auc = float(np.nanmean(aucs))
    return dict(auc=auc, acc=float((pred == labels).mean()), sens=sens, spec=spec, conf=conf.tolist())


def load(path, split):
    d = np.load(path)
    x = d[f"{split}_images"].astype(np.float32) / 255.0
    x = x[:, None] if x.ndim == 3 else x.transpose(0, 3, 1, 2)
    y = d[f"{split}_labels"].reshape(-1).astype(np.int64)
    return (x - 0.5) / 0.5, y


def torch_run(path, a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(a.threads)
    t0 = time.perf_counter()
    (xtr, ytr), (xva, yva), (xte, yte) = (load(path, s) for s in ("train", "val", "test"))
    load_s = time.perf_counter() - t0
    k = int(max(ytr.max(), yva.max(), yte.max())) + 1
    c, side = xtr.shape[1], xtr.shape[2]
    s = side // 4
    model = nn.Sequential(
        nn.Conv2d(c, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(64 * s * s, 128), nn.ReLU(), nn.Linear(128, k))
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    xtr_t, ytr_t = torch.from_numpy(xtr), torch.from_numpy(ytr)

    def probs(x):
        model.eval()
        with torch.no_grad():
            out = torch.cat([torch.softmax(model(torch.from_numpy(x[i:i + 256])), 1) for i in range(0, len(x), 256)])
        model.train()
        return out.numpy()

    best = (-1.0, 0.0, 0, None)
    compute = 0.0
    t_all = time.perf_counter()
    for ep in range(1, a.epochs + 1):
        t = time.perf_counter()
        perm = torch.randperm(len(xtr_t))
        for i in range(0, len(perm), a.batch):
            idx = perm[i:i + a.batch]
            loss = nn.functional.cross_entropy(model(xtr_t[idx]), ytr_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        compute += time.perf_counter() - t
        v = report(probs(xva), yva, k)
        if v["auc"] > best[0] or (v["auc"] == best[0] and v["acc"] > best[1]):
            best = (v["auc"], v["acc"], ep, {n: p.clone() for n, p in model.state_dict().items()})
    total = time.perf_counter() - t_all
    model.load_state_dict(best[3])
    t = time.perf_counter()
    r = report(probs(xte), yte, k)
    test_ms = (time.perf_counter() - t) * 1e3
    return dict(lib="pytorch", best_epoch=best[2], val_auc=best[0], test_auc=r["auc"], test_acc=r["acc"],
                sensitivity=r["sens"], specificity=r["spec"], confusion=r["conf"], train_seconds=total,
                train_images_per_s=len(xtr) * a.epochs / compute, test_inference_ms=test_ms, load_seconds=load_s,
                threads=a.threads, n_test=len(yte))


def pretensor_run(path, a, out_json):
    exe = os.path.join(ROOT, "target", "release", "examples", "medmnist")
    cmd = [exe, path, "--epochs", str(a.epochs), "--batch", str(a.batch), "--lr", str(a.lr), "--seed", str(a.seed), "--json", out_json]
    subprocess.run(cmd, check=True, env={**os.environ, "RAYON_NUM_THREADS": str(a.threads)}, stdout=subprocess.DEVNULL)
    return json.load(open(out_json))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+", help="MedMNIST names (e.g. pneumoniamnist) or .npz paths")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4, help="threads for BOTH libraries")
    ap.add_argument("--out", default=None, help="results folder (default benchmarks/medmnist-<date>)")
    a = ap.parse_args()
    subprocess.run(["cargo", "build", "--release", "-q", "-p", "pretensor", "--example", "medmnist"], cwd=ROOT, check=True)
    out_dir = a.out or os.path.join(ROOT, "benchmarks", f"medmnist-{datetime.date.today().isoformat()}")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    exe = os.path.join(ROOT, "target", "release", "examples", "medmnist")
    for item in a.datasets:
        path = os.path.expanduser(item)
        if not (path.endswith(".npz") and os.path.exists(path)):
            # pretensor (Rust) downloads and validates the file, then prints its path
            path = subprocess.run([exe, item, "--download-only"], check=True, capture_output=True, text=True).stdout.strip().splitlines()[-1]
        name = os.path.splitext(os.path.basename(path))[0]
        print(f"\n=== {name} ({a.epochs} epochs, batch {a.batch}, lr {a.lr}, {a.threads} threads each) ===", flush=True)
        p = pretensor_run(path, a, os.path.join(out_dir, f"{name}_pretensor.json"))
        t = torch_run(path, a)
        json.dump(t, open(os.path.join(out_dir, f"{name}_pytorch.json"), "w"))
        print(f"{'':<28}{'PyTorch':>12}{'pretensor':>12}")
        for label, key, fmt in (("test AUC", "test_auc", "{:.3f}"), ("test ACC", "test_acc", "{:.3f}"),
                                ("best epoch (val AUC)", "best_epoch", "{}"), ("training time (s)", "train_seconds", "{:.1f}"),
                                ("training images/s", "train_images_per_s", "{:.0f}"), ("test inference (ms)", "test_inference_ms", "{:.1f}")):
            print(f"{label:<28}{fmt.format(t[key]):>12}{fmt.format(p[key]):>12}")
        for c in range(len(p["sensitivity"])):
            print(f"{'class ' + str(c) + ' sens / spec':<28}{t['sensitivity'][c]:>6.3f}/{t['specificity'][c]:<5.3f}{p['sensitivity'][c]:>6.3f}/{p['specificity'][c]:.3f}")
        print(f"speed: pretensor trains {t['train_seconds'] / p['train_seconds']:.2f}x as fast as PyTorch on this machine")
        for lib, r in (("pytorch", t), ("pretensor", p)):
            rows.append(dict(dataset=name, lib=lib, epochs=a.epochs, batch=a.batch, lr=a.lr, threads=a.threads, seed=a.seed,
                             best_epoch=r["best_epoch"], val_auc=round(r["val_auc"], 4), test_auc=round(r["test_auc"], 4),
                             test_acc=round(r["test_acc"], 4), train_seconds=round(r["train_seconds"], 3),
                             train_images_per_s=round(r["train_images_per_s"], 1), test_inference_ms=round(r["test_inference_ms"], 3),
                             sensitivity=" ".join(f"{v:.4f}" for v in r["sensitivity"]),
                             specificity=" ".join(f"{v:.4f}" for v in r["specificity"]),
                             confusion=json.dumps(r["confusion"])))
    with open(os.path.join(out_dir, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {os.path.join(out_dir, 'results.csv')}")
    print(f"Machine: {sys.platform}, PyTorch {torch.__version__}. For research/education only; not a diagnostic tool.")


if __name__ == "__main__":
    main()
