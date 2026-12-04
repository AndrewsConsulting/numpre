"""numpre vs NumPy stress suite — one command.

    python3 stress/run.py            # full run (a few minutes)
    python3 stress/run.py --quick    # smaller sizes

What it does:
 1. Generates one random transformer (~T=256, D=512, 8 layers, 8 heads / 2 KV
    heads, vocab 8192 by default) and saves the weights once, so both libraries
    use identical numbers.
 2. Runs NumPy, numpre on all cores and numpre on 1 core (NumPy's elementwise
    ops are single-threaded, so the 1-core column is the like-for-like one).
 3. Checks that numpre's and NumPy's transformer logits agree.
 4. Prints a table and writes stress/report.md + stress/results.json.
"""
import json
import os
import platform
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
QUICK = "--quick" in sys.argv
WD = os.path.join(HERE, "work")


def gen_weights():
    c = dict(t=256, d=512, h=8, kv=2, hd=64, layers=8, ffn=1408, vocab=8192)
    if QUICK:
        c.update(t=128, layers=4)
    r = np.random.default_rng(0)
    D, H, KV, hd, Fd, V = c["d"], c["h"], c["kv"], c["hd"], c["ffn"], c["vocab"]
    n = lambda *s, sd=0.02: (r.standard_normal(s) * sd).astype(np.float32)
    W = {"embed": n(V, D, sd=1.0), "norm": 1 + n(D), "lm_head": n(D, V)}
    for l in range(c["layers"]):
        W.update({f"l{l}.norm1": 1 + n(D), f"l{l}.norm2": 1 + n(D),
                  f"l{l}.wq": n(D, H * hd), f"l{l}.wk": n(D, KV * hd), f"l{l}.wv": n(D, KV * hd),
                  f"l{l}.wo": n(H * hd, D), f"l{l}.wgate": n(D, Fd), f"l{l}.wup": n(D, Fd), f"l{l}.wdown": n(Fd, D)})
    os.makedirs(WD, exist_ok=True)
    off, lines, blobs = 0, [], []
    for k, v in W.items():
        rr, cc = (1, v.shape[0]) if v.ndim == 1 else v.shape
        lines.append(f"{k} {rr} {cc} {off}")
        blobs.append(v.ravel())
        off += v.size
    np.concatenate(blobs).tofile(os.path.join(WD, "weights.bin"))
    tokens = r.integers(0, V, c["t"])
    with open(os.path.join(WD, "manifest.txt"), "w") as f:
        f.write("\n".join([f"cfg {k} {v}" for k, v in c.items()] + ["tokens " + ",".join(map(str, tokens))] + lines) + "\n")
    params = sum(v.size for v in W.values())
    return c, params


def run(cmd, env=None):
    print("  $", " ".join(cmd), flush=True)
    out = subprocess.run(cmd, cwd=ROOT, env={**os.environ, **(env or {})}, capture_output=True, text=True)
    if out.returncode != 0:
        print(out.stderr[-3000:])
        sys.exit(f"command failed: {' '.join(cmd)}")
    return [json.loads(l) for l in out.stdout.splitlines() if l.startswith("{")]


def main():
    print("1/5 building numpre (release)...")
    subprocess.run(["cargo", "build", "--release", "-q", "-p", "numpre", "--example", "stress"], cwd=ROOT, check=True)
    exe = os.path.join(ROOT, "target", "release", "examples", "stress")
    print("2/5 generating shared transformer weights...")
    c, params = gen_weights()
    extra = ["--quick"] if QUICK else []
    print("3/5 NumPy...")
    npres = run([sys.executable, os.path.join(HERE, "stress_numpy.py"), WD] + extra)
    print("4/5 numpre (all cores) and numpre (1 core)...")
    nr = run([exe, WD] + extra)
    nr1 = run([exe, WD] + extra, env={"RAYON_NUM_THREADS": "1"})

    a = np.fromfile(os.path.join(WD, "numpre_logits.bin"), dtype=np.float32)
    b = np.fromfile(os.path.join(WD, "numpy_logits.bin"), dtype=np.float32)
    rel = float(np.abs(a - b).max() / np.abs(b).max())
    agree = float((a.reshape(c["t"], -1).argmax(1) == b.reshape(c["t"], -1).argmax(1)).mean())

    print("5/5 report")
    times = lambda rs: {r["name"]: r for r in rs if "name" in r}
    info = lambda rs, k: next((r["value"] for r in rs if r.get("info") == k), None)
    tn, t1, tp = times(nr), times(nr1), times(npres)
    rows = []
    for name in tn:
        if name.endswith("allocations"):
            continue
        p = tp.get(name.replace(" (fused)", " (operators)")) if name.endswith("(fused)") else tp.get(name)
        if not p:
            continue
        speed = p["ms"] / tn[name]["ms"] if tn[name]["ms"] > 0 else float("nan")
        speed1 = p["ms"] / t1[name]["ms"] if name in t1 and t1[name]["ms"] > 0 else float("nan")
        rows.append((name, p["ms"], tn[name]["ms"], t1.get(name, {}).get("ms", float("nan")), speed, speed1))

    hw = f"{platform.platform()} | {platform.processor() or platform.machine()} | numpre threads {info(nr, 'threads')}"
    md = [f"# numpre vs NumPy stress report{' (quick)' if QUICK else ''}", "",
          f"- Machine: {hw}", f"- NumPy: {info(npres, 'version')}", f"- numpre matmul backend: {info(nr, 'matmul_backend')} (NUMPRE_NO_BLAS=1 forces pure Rust)",
          f"- numpre math backend (exp/ln/sqrt/tanh): {info(nr, 'math_backend')} (NUMPRE_NO_ACCEL=1 forces Rust)",
          f"- Transformer: {params / 1e6:.1f}M params, T={c['t']}, D={c['d']}, layers={c['layers']}, heads={c['h']}/{c['kv']} KV, vocab={c['vocab']} (float32)",
          f"- **Correctness:** numpre vs NumPy logits max rel err = {rel:.2e}, top-1 agreement = {agree:.0%}",
          f"- Peak memory (whole suite): NumPy {info(npres, 'peak_rss_mb')} MB, numpre {info(nr, 'peak_rss_mb')} MB", "",
          "Speed-up = NumPy time / numpre time (>1 means numpre is faster). Best of N runs.", "",
          "| Workload | NumPy ms | numpre ms (all cores) | numpre ms (1 core) | speed-up (all) | speed-up (1 core) |",
          "|---|---:|---:|---:|---:|---:|"]
    for n_, p, x, x1, s, s1 in rows:
        md.append(f"| {n_} | {p:.3f} | {x:.3f} | {x1:.3f} | {s:.2f}× | {s1:.2f}× |")
    alloc = [r for r in nr if r.get("name", "").endswith("allocations") or "fresh" in r]
    if alloc:
        md += ["", "numpre allocator (fresh system allocations vs pooled reuses):"]
        md += [f"- {r['name']}: fresh {r['fresh']}, reused {r['reused']}" for r in alloc]
    wins = sum(1 for r in rows if r[5] > 1.05)
    losses = sum(1 for r in rows if r[5] < 0.95)
    md += ["", f"Like-for-like (1 core): numpre faster on {wins}, slower on {losses}, within ±5% on {len(rows) - wins - losses} of {len(rows)} workloads."]
    text = "\n".join(md)
    print("\n" + text)
    open(os.path.join(HERE, "report.md"), "w").write(text + "\n")
    json.dump({"numpy": npres, "numpre": nr, "numpre_1core": nr1, "logits_rel_err": rel, "top1_agree": agree},
              open(os.path.join(HERE, "results.json"), "w"), indent=1)
    if rel > 1e-3:
        sys.exit("CORRECTNESS FAILURE: logits differ")


if __name__ == "__main__":
    main()
