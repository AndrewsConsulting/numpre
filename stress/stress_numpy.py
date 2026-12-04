"""NumPy side of the stress suite (same workloads/names as numpre/examples/stress.rs).
Written the way an experienced NumPy user would write it (batched matmul for heads,
in-place ops where idiomatic)."""
import json
import resource
import sys
import time

import numpy as np

F = np.float32


def best(reps, f):
    f()
    b = float("inf")
    for _ in range(reps):
        t = time.perf_counter()
        f()
        b = min(b, time.perf_counter() - t)
    return b * 1e3


def emit(name, ms, **extra):
    print(json.dumps({"lib": "numpy", "name": name, "ms": round(ms, 4), **extra}), flush=True)


def load(d):
    allw = np.fromfile(f"{d}/weights.bin", dtype=F)
    w, cfg, tokens = {}, {}, []
    for line in open(f"{d}/manifest.txt"):
        p = line.split()
        if p[0] == "cfg":
            cfg[p[1]] = int(p[2])
        elif p[0] == "tokens":
            tokens = [int(x) for x in p[1].split(",")]
        else:
            r, c, off = int(p[1]), int(p[2]), int(p[3])
            a = allw[off:off + r * c]
            w[p[0]] = a if r == 1 else a.reshape(r, c)
    return cfg, w, np.array(tokens)


def rmsnorm(x, w):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + F(1e-5)) * w


def prefill(c, w, tokens):
    T, H, KV, hd = len(tokens), c["h"], c["kv"], c["hd"]
    rep = H // KV
    mask = np.triu(np.full((T, T), -np.inf, dtype=F), 1)
    x = w["embed"][tokens]
    for l in range(c["layers"]):
        g = lambda n: w[f"l{l}.{n}"]
        h = rmsnorm(x, g("norm1"))
        q = (h @ g("wq")).reshape(T, H, hd).transpose(1, 0, 2)
        k = np.repeat((h @ g("wk")).reshape(T, KV, hd).transpose(1, 0, 2), rep, 0)
        v = np.repeat((h @ g("wv")).reshape(T, KV, hd).transpose(1, 0, 2), rep, 0)
        s = q @ k.transpose(0, 2, 1) * F(1 / np.sqrt(hd)) + mask
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        x = x + (s @ v).transpose(1, 0, 2).reshape(T, H * hd) @ g("wo")
        h = rmsnorm(x, g("norm2"))
        a = h @ g("wgate")
        x = x + (a / (1 + np.exp(-a)) * (h @ g("wup"))) @ g("wdown")
    return rmsnorm(x, w["norm"]) @ w["lm_head"]


def decode_step(c, w, token):
    x = w["embed"][[token]]
    for l in range(c["layers"]):
        g = lambda n: w[f"l{l}.{n}"]
        h = rmsnorm(x, g("norm1"))
        q = h @ g("wq")
        _k = h @ g("wk")
        _v = h @ g("wv")
        x = x + q @ g("wo")
        h = rmsnorm(x, g("norm2"))
        a = h @ g("wgate")
        x = x + (a / (1 + np.exp(-a)) * (h @ g("wup"))) @ g("wdown")
    return rmsnorm(x, w["norm"]) @ w["lm_head"]


def main():
    d = sys.argv[1]
    quick = "--quick" in sys.argv
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    run = lambda n: only is None or n.startswith(only)
    reps = 2 if quick else 5
    np.seterr(over="ignore")

    if run("transformer"):
        c, w, tokens = load(d)
        logits = prefill(c, w, tokens)
        logits.astype(F).tofile(f"{d}/numpy_logits.bin")
        emit("transformer prefill (T tokens, full model)", best(reps, lambda: prefill(c, w, tokens)))
        emit("transformer decode-shaped (16 tokens, matvec)", best(reps, lambda: [decode_step(c, w, int(tokens[i % len(tokens)])) for i in range(16)]))

    sizes = [10_000, 1_000_000, 10_000_000] + ([] if quick else [50_000_000])
    if run("elementwise"):
        for n in sizes:
            a, b, cc = (np.linspace(lo, lo + 1, n, dtype=F) for lo in (0, 1, 2))
            emit(f"elementwise a*b+c n={n} (operators)", best(reps, lambda: a * b + cc))
            emit(f"elementwise exp(sqrt(a))*2 n={n}", best(reps, lambda: np.exp(np.sqrt(a)) * F(2)))
            emit(f"math exp(a) n={n}", best(reps, lambda: np.exp(a)))
            emit(f"math tanh(a) n={n}", best(reps, lambda: np.tanh(a)))
    if run("small"):
        x = np.linspace(0, 1, 64, dtype=F)
        emit("small arrays: 100k x ((x*2+1).sum()) on 64 elems", best(min(reps, 3), lambda: sum(float((x * F(2) + F(1)).sum()) for _ in range(100_000))))
    big = 2048 if quick else 4096
    if run("reduce"):
        m = np.linspace(0, 1, big * big, dtype=F).reshape(big, big)
        emit(f"sum all {big}x{big}", best(reps, lambda: m.sum()))
        emit(f"sum axis0 {big}x{big}", best(reps, lambda: m.sum(0)))
        emit(f"sum axis1 {big}x{big}", best(reps, lambda: m.sum(1)))
        emit(f"max axis1 {big}x{big}", best(reps, lambda: m.max(1)))
    if run("broadcast"):
        col = np.linspace(0, 1, big, dtype=F).reshape(big, 1)
        row = np.linspace(1, 2, big, dtype=F)
        emit(f"broadcast outer col*row {big}x{big}", best(reps, lambda: col * row))
        m = np.linspace(0, 1, big * big, dtype=F).reshape(big, big)
        emit(f"broadcast m - row {big}x{big}", best(reps, lambda: m - row))
        emit(f"transpose add m + m.T {big}x{big}", best(reps, lambda: m + m.T))
    if run("views"):
        m = np.linspace(0, 1, big * big, dtype=F).reshape(big, big)

        def views():
            for i in range(100_000):
                s = m[i % 100:1000, ::2]
                s.T
                m.reshape(big // 2, big * 2)
        emit("views: 100k slice+transpose+reshape", best(min(reps, 3), views))
    if run("matmul"):
        for s in [256, 512, 1024] + ([] if quick else [2048]):
            x = np.linspace(-1, 1, s * s, dtype=F).reshape(s, s)
            ms = best(min(reps, 3), lambda: x @ x)
            emit(f"matmul {s}x{s}", ms, gflops=round(2 * s**3 / ms / 1e6, 2))
        v = np.linspace(-1, 1, 4096, dtype=F).reshape(1, 4096)
        wm = np.linspace(-1, 1, 4096 * 4096, dtype=F).reshape(4096, 4096)
        emit("matvec 1x4096 @ 4096x4096", best(reps, lambda: v @ wm))
    if run("memory"):
        x = np.linspace(0, 1, 1_000_000, dtype=F)
        emit("hot loop 200x (x*2+1).sum() on 1M", best(1, lambda: [float((x * F(2) + F(1)).sum()) for _ in range(200)]))

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss / 1e6 if sys.platform == "darwin" else rss / 1e3
    blas = "unknown"
    try:
        cfg = np.show_config(mode="dicts")
        blas = cfg["Build Dependencies"]["blas"]["name"]
    except Exception:
        pass
    print(json.dumps({"lib": "numpy", "info": "peak_rss_mb", "value": round(rss_mb, 1)}))
    print(json.dumps({"lib": "numpy", "info": "version", "value": f"{np.__version__} ({blas})"}))


if __name__ == "__main__":
    main()
