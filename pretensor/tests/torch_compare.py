"""pretensor vs PyTorch: same CNN, same weights, same batch.

    pip3 install torch numpy
    python3 pretensor/tests/torch_compare.py            # batch 64, 28x28
    python3 pretensor/tests/torch_compare.py --batch 128

Checks that logits, loss and every parameter gradient match PyTorch, then
times a full training step (forward + backward + SGD) and inference in both.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--side", type=int, default=28)
    ap.add_argument("--classes", type=int, default=10)
    ap.add_argument("--steps", type=int, default=20)
    a = ap.parse_args()
    torch.manual_seed(0)
    s = a.side // 4
    model = nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * s * s, a.classes))
    x = torch.rand(a.batch, 1, a.side, a.side)
    y = torch.randint(0, a.classes, (a.batch,))
    params = [model[0].weight, model[0].bias, model[3].weight, model[3].bias, model[7].weight, model[7].bias]

    subprocess.run(["cargo", "build", "--release", "-q", "-p", "pretensor", "--example", "torch_check"], cwd=ROOT, check=True)
    exe = os.path.join(ROOT, "target", "release", "examples", "torch_check")
    with tempfile.TemporaryDirectory() as d:
        open(f"{d}/cfg.txt", "w").write(f"{a.batch} {a.side} {a.classes} {a.steps}")
        for i, p in enumerate(params):
            v = p.detach().numpy()
            if i == 4:  # torch Linear stores [out, in]; pretensor stores [in, out]
                v = v.T
            np.ascontiguousarray(v, dtype=np.float32).tofile(f"{d}/p{i}.bin")
        x.numpy().astype(np.float32).tofile(f"{d}/x.bin")
        y.numpy().astype(np.float32).tofile(f"{d}/y.bin")
        out = subprocess.run([exe, d], capture_output=True, text=True, check=True).stdout
        timing = json.loads(out.strip().splitlines()[-1])

        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y)
        loss.backward()
        rel = lambda a_, b_: float(np.abs(a_ - b_).max() / (np.abs(b_).max() + 1e-12))
        rs_logits = np.fromfile(f"{d}/rs_logits.bin", dtype=np.float32).reshape(a.batch, -1)
        rows = [("logits", rel(rs_logits, logits.detach().numpy())),
                ("loss", rel(np.fromfile(f"{d}/rs_loss.bin", dtype=np.float32), np.array([loss.item()])))]
        names = ["conv1.weight", "conv1.bias", "conv2.weight", "conv2.bias", "fc.weight", "fc.bias"]
        for i, (nm, p) in enumerate(zip(names, params)):
            g = p.grad.numpy()
            if i == 4:
                g = g.T
            rows.append((f"grad {nm}", rel(np.fromfile(f"{d}/rs_g{i}.bin", dtype=np.float32).reshape(g.shape), g)))

    ok = all(r < 1e-4 for _, r in rows)
    print(f"Correctness vs PyTorch {torch.__version__} (max relative error):")
    for nm, r in rows:
        print(f"  {'PASS' if r < 1e-4 else 'FAIL'}  {nm:<20} {r:.2e}")

    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    def step():
        l = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        l.backward()
        opt.step()

    for _ in range(3):
        step()
    t = time.perf_counter()
    for _ in range(a.steps):
        step()
    torch_train = (time.perf_counter() - t) * 1e3 / a.steps
    with torch.no_grad():
        t = time.perf_counter()
        for _ in range(a.steps):
            model(x)
        torch_infer = (time.perf_counter() - t) * 1e3 / a.steps

    print(f"\nSpeed, batch {a.batch} of 1x{a.side}x{a.side} images (ms per step, lower is better):")
    print(f"  {'':<22}{'PyTorch':>10}{'pretensor':>12}{'speed-up':>10}")
    print(f"  {'train step':<22}{torch_train:>10.2f}{timing['train_step_ms']:>12.2f}{torch_train / timing['train_step_ms']:>9.2f}x")
    print(f"  {'inference':<22}{torch_infer:>10.2f}{timing['inference_ms']:>12.2f}{torch_infer / timing['inference_ms']:>9.2f}x")
    print(f"  threads: PyTorch {torch.get_num_threads()}, pretensor {timing['threads']}; pretensor Accelerate: {timing['accelerate']}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
