"""Run the MAPLE-style breast pipeline in pretensor (Rust) and PyTorch and compare
accuracy, speed and memory.

    pip3 install torch numpy
    python3 pretensor/tests/maple_compare.py                       # breastmnist_128, 20+20 epochs, 4 threads
    python3 pretensor/tests/maple_compare.py breastmnist_224 --threads 4 --seeds 0 1 2

pretensor downloads the dataset itself (Rust). Both use the same method,
settings and thread count. Writes benchmarks/maple-<dataset>-<date>/.
For research and education only; not a diagnostic tool.
"""
import argparse
import csv
import datetime
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))

ROWS = [
    ("Stage 1 only: test AUC", "stage1_test_auc", "{:.3f}", "higher"),
    ("Two-stage: test AUC", "stage2_test_auc", "{:.3f}", "higher"),
    ("Two-stage: sensitivity (positive class)", "stage2_sens", "{:.3f}", "higher"),
    ("Two-stage: specificity", "stage2_spec", "{:.3f}", "higher"),
    ("Two-stage: accuracy", "stage2_acc", "{:.3f}", "higher"),
    ("Stage 1 training (s)", "stage1_train_s", "{:.1f}", "lower"),
    ("Stage 2 training (s)", "stage2_train_s", "{:.1f}", "lower"),
    ("Inference, end to end (ms/image)", "infer_ms_per_image", "{:.2f}", "lower"),
    ("Peak memory (MB)", "peak_rss_mb", "{:.0f}", "lower"),
    ("Memory after loading libs + data (MB)", "rss_after_load_mb", "{:.0f}", "lower"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="?", default="breastmnist_128")
    ap.add_argument("--epochs1", type=int, default=20)
    ap.add_argument("--epochs2", type=int, default=20)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--min-sens", type=float, default=0.0, help="minimum sensitivity when choosing the threshold on validation")
    a = ap.parse_args()
    subprocess.run(["cargo", "build", "--release", "-q", "-p", "pretensor", "--example", "maple_breast"], cwd=ROOT, check=True)
    exe = os.path.join(ROOT, "target", "release", "examples", "maple_breast")
    path = a.dataset
    if not (path.endswith(".npz") and os.path.exists(os.path.expanduser(path))):
        path = subprocess.run([exe.replace("maple_breast", "medmnist"), a.dataset, "--download-only"], capture_output=True, text=True, check=False).stdout.strip().splitlines()
        if not path:
            subprocess.run(["cargo", "build", "--release", "-q", "-p", "pretensor", "--example", "medmnist"], cwd=ROOT, check=True)
            path = subprocess.run([exe.replace("maple_breast", "medmnist"), a.dataset, "--download-only"], capture_output=True, text=True, check=True).stdout.strip().splitlines()
        path = path[-1]
    path = os.path.expanduser(path)
    name = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(ROOT, "benchmarks", f"maple-{name}-{datetime.date.today().isoformat()}")
    os.makedirs(out, exist_ok=True)
    common = ["--epochs1", str(a.epochs1), "--epochs2", str(a.epochs2), "--min-sens", str(a.min_sens), "--out-dir", out]
    results = {"pytorch": [], "pretensor": []}
    for seed in a.seeds:
        print(f"seed {seed}: pretensor ...", flush=True)
        jr = os.path.join(out, f"pretensor_seed{seed}.json")
        subprocess.run([exe, path, "--seed", str(seed), "--json", jr] + common, check=True,
                       env={**os.environ, "RAYON_NUM_THREADS": str(a.threads)}, stdout=subprocess.DEVNULL)
        results["pretensor"].append(json.load(open(jr)))
        print(f"seed {seed}: PyTorch ...", flush=True)
        jt = os.path.join(out, f"pytorch_seed{seed}.json")
        subprocess.run([sys.executable, os.path.join(HERE, "maple_breast_torch.py"), path, "--seed", str(seed), "--threads", str(a.threads), "--json", jt] + common,
                       check=True, stdout=subprocess.DEVNULL)
        results["pytorch"].append(json.load(open(jt)))

    def agg(lib, key):
        v = np.array([r[key] for r in results[lib]], dtype=float)
        return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)

    print(f"\nMAPLE-style pipeline on {name}: {len(a.seeds)} seed(s), {a.threads} threads each, epochs {a.epochs1}+{a.epochs2}")
    print(f"{'':<42}{'PyTorch':>16}{'pretensor':>16}   better")
    rows = []
    for label, key, fmt, better in ROWS:
        (tm, ts), (pm, ps) = agg("pytorch", key), agg("pretensor", key)
        cell = lambda m, s: (fmt.format(m) + (f" ±{fmt.format(s)}" if len(a.seeds) > 1 else ""))
        win = "-" if abs(tm - pm) < 1e-9 else ("pretensor" if (pm > tm) == (better == "higher") else "PyTorch")
        print(f"{label:<42}{cell(tm, ts):>16}{cell(pm, ps):>16}   {win}")
        rows.append(dict(metric=label, pytorch_mean=round(tm, 4), pytorch_sd=round(ts, 4), pretensor_mean=round(pm, 4), pretensor_sd=round(ps, 4), better=better))
    t_tr = agg("pytorch", "stage1_train_s")[0] + agg("pytorch", "stage2_train_s")[0]
    p_tr = agg("pretensor", "stage1_train_s")[0] + agg("pretensor", "stage2_train_s")[0]
    print(f"\nTotal training: pretensor {t_tr / p_tr:.2f}x as fast as PyTorch | inference {agg('pytorch', 'infer_ms_per_image')[0] / agg('pretensor', 'infer_ms_per_image')[0]:.2f}x "
          f"| peak memory {agg('pretensor', 'peak_rss_mb')[0] / agg('pytorch', 'peak_rss_mb')[0]:.2f}x of PyTorch's")
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"Saved {out}/summary.csv, per-seed JSON and sample reports. Research/education only; not a diagnostic tool.")


if __name__ == "__main__":
    main()
