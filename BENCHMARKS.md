# Benchmarks: numpre vs NumPy

All numbers on this page were measured, not estimated. Each run's raw output is in a dated folder next to this file, and anyone can rerun the suite (see [Reproduce](#reproduce)).

## Apple M4: 4 December 2026 ([raw data](benchmarks/m4-2026-12-04/))

- **Machine:** MacBook Air, Apple M4, macOS 26.6.2 (arm64), 10 threads
- **NumPy:** NumPy 2.5.2 (Apple Accelerate)
- **numpre backends:** matmul through Apple Accelerate; exp/ln/sqrt/tanh through Apple Accelerate vForce
- **Correctness check:** a 19.7M-parameter transformer, T=128, D=512, 4 layers, 8 heads / 2 KV heads, vocab 8192, float32 gave the same outputs in both libraries:
  - max relative difference 5.77e-07;
  - 100% of positions picked the same top token.
- **Peak memory, whole suite:** numpre 480.4 MB, NumPy 560.5 MB. The transformer pass reused 327 pooled buffers and made 0 new allocations.
- **Result:** numpre was at least 5% faster (speed-up ≥ 1.05×) on **27 of 31 workloads with all cores** and on **17 of 31 on a single core**.

### NumPy vs numpre, side by side
Time for each workload: green is NumPy, blue is numpre on all 10 cores, orange is numpre on 1 core. Shorter bars are faster.

![Time per workload: NumPy vs numpre on Apple M4](benchmarks/m4-2026-12-04/times.svg)

### Speed-up over NumPy
The same results as one ratio per workload: NumPy time ÷ numpre time. The vertical NumPy line is 1×; dots to its right mean numpre was faster.

![numpre speed-up over NumPy per workload, Apple M4](benchmarks/m4-2026-12-04/speedups.svg)

### How each Mac-specific change moved the results
The same M4 ran three versions of numpre:
1. pure Rust;
2. plus Apple Accelerate for matmul;
3. plus Accelerate vForce for maths functions and ARM-native min/max.

![Speed-ups across three runs](benchmarks/m4-2026-12-04/progression.svg)

### All results
Times are in milliseconds, best of several runs. Speed-up is NumPy time ÷ numpre time, so above 1× means numpre is faster.

| Workload | NumPy ms | numpre ms, all cores | numpre ms, 1 core | Speed-up, all cores | Speed-up, 1 core |
|---|---:|---:|---:|---:|---:|
| transformer prefill (T tokens, full model) | 12.137 | 12.246 | 13.780 | 0.99× | 0.88× |
| transformer decode-shaped (16 tokens, matvec) | 20.087 | 17.054 | 17.920 | 1.18× | 1.12× |
| elementwise a\*b+c n=10000 (operators) | 0.005 | 0.005 | 0.006 | 1.17× | 0.92× |
| elementwise a\*b+c n=10000 (fused) | 0.005 | 0.003 | 0.005 | 1.86× | 1.15× |
| elementwise exp(sqrt(a))\*2 n=10000 | 0.030 | 0.021 | 0.029 | 1.44× | 1.04× |
| math exp(a) n=10000 | 0.025 | 0.007 | 0.009 | 3.53× | 2.63× |
| math tanh(a) n=10000 | 0.015 | 0.011 | 0.015 | 1.30× | 0.95× |
| elementwise a\*b+c n=1000000 (operators) | 0.351 | 0.170 | 0.490 | 2.06× | 0.72× |
| elementwise a\*b+c n=1000000 (fused) | 0.351 | 0.101 | 0.358 | 3.50× | 0.98× |
| elementwise exp(sqrt(a))\*2 n=1000000 | 2.776 | 0.450 | 2.833 | 6.16× | 0.98× |
| math exp(a) n=1000000 | 2.402 | 0.132 | 0.919 | 18.23× | 2.61× |
| math tanh(a) n=1000000 | 1.291 | 0.197 | 1.516 | 6.56× | 0.85× |
| elementwise a\*b+c n=10000000 (operators) | 4.386 | 3.068 | 5.152 | 1.43× | 0.85× |
| elementwise a\*b+c n=10000000 (fused) | 4.386 | 1.775 | 3.436 | 2.47× | 1.28× |
| elementwise exp(sqrt(a))\*2 n=10000000 | 28.120 | 3.515 | 23.754 | 8.00× | 1.18× |
| math exp(a) n=10000000 | 24.005 | 1.382 | 7.820 | 17.37× | 3.07× |
| math tanh(a) n=10000000 | 12.904 | 1.976 | 11.190 | 6.53× | 1.15× |
| small arrays: 100k x ((x\*2+1).sum()) on 64 elems | 201.960 | 82.281 | 84.751 | 2.45× | 2.38× |
| sum all 2048x2048 | 1.375 | 0.287 | 0.585 | 4.79× | 2.35× |
| sum axis0 2048x2048 | 0.657 | 0.503 | 0.510 | 1.30× | 1.29× |
| sum axis1 2048x2048 | 0.890 | 0.258 | 0.502 | 3.45× | 1.77× |
| max axis1 2048x2048 | 0.704 | 0.253 | 0.818 | 2.79× | 0.86× |
| broadcast outer col\*row 2048x2048 | 1.323 | 0.204 | 0.369 | 6.48× | 3.59× |
| broadcast m - row 2048x2048 | 1.152 | 0.542 | 0.615 | 2.13× | 1.87× |
| transpose add m + m.T 2048x2048 | 10.574 | 3.507 | 10.046 | 3.02× | 1.05× |
| views: 100k slice+transpose+reshape | 44.133 | 24.855 | 25.059 | 1.78× | 1.76× |
| matmul 256x256 | 0.042 | 0.044 | 0.044 | 0.94× | 0.94× |
| matmul 512x512 | 0.285 | 0.296 | 0.298 | 0.96× | 0.96× |
| matmul 1024x1024 | 2.179 | 2.251 | 2.193 | 0.97× | 0.99× |
| matvec 1x4096 @ 4096x4096 | 1.857 | 1.435 | 1.140 | 1.29× | 1.63× |
| hot loop 200x (x\*2+1).sum() on 1M | 89.156 | 68.941 | 150.065 | 1.29× | 0.59× |

### How to read this fairly
- NumPy runs elementwise operations on one core, while numpre uses all cores. **The 1-core column is the like-for-like comparison**; the all-cores column shows what numpre's parallelism adds.
- matmul is a tie (0.94–0.99×) because both libraries call Apple Accelerate.
- numpre is still slower on 1 core for the hot loop `(x*2+1).sum()` (0.59×), `max` along rows (0.86×), `tanh` on 1M elements (0.85×) and plain `a*b+c` on 1M–10M elements (0.72–0.85×).
- The test machine is a fanless MacBook Air, so 1-core times vary between runs as it heats up. The full run (`python3 stress/run.py`) uses larger sizes and is steadier than `--quick`.
- The maths speed-ups are specific to macOS (Apple Accelerate). On Linux and Intel, NumPy's SIMD `exp`/`tanh` beat numpre's portable fallback.

## pretensor vs PyTorch on Apple M4: 4 December 2026 ([raw data](benchmarks/pretensor-m4-2026-12-04/))
The same small CNN in both libraries (conv 16 → pool → conv 32 → pool → linear) on 1×28×28 images. Both get identical weights and the same batch.

- **Correctness:** logits, loss and all six parameter gradients matched PyTorch 2.15.0 (max relative error 1.6e-6).
- **Machine:** the same MacBook Air M4. pretensor uses Apple Accelerate; PyTorch runs **on the CPU** (not its MPS GPU backend).
- **Command:** `python3 pretensor/tests/torch_compare.py` (add `RAYON_NUM_THREADS=4` to match PyTorch's 4 threads).

| Run | Batch | Threads (PyTorch / pretensor) | Train step, PyTorch ms | Train step, pretensor ms | Train speed-up | Inference, PyTorch ms | Inference, pretensor ms | Inference speed-up |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| matched threads | 64 | 4 / 4 | 11.34 | 9.04 | **1.25×** | 2.84 | 3.34 | 0.85× |
| default threads | 64 | 4 / 10 | 11.38 | 8.06 | 1.41× | 2.82 | 3.11 | 0.91× |
| default threads | 128 | 4 / 10 | 21.61 | 19.24 | 1.12× | 5.17 | 7.27 | 0.71× |

What this shows, and what it doesn't:
- With the same number of threads, pretensor's training step (forward + backward + SGD) was 1.25× faster than PyTorch's on the CPU.
- Inference is slower in every run (0.71–0.91×), and the training lead shrinks at batch 128.
- Each figure comes from a single run on a fanless laptop. PyTorch's MPS GPU backend was not compared.

## Reproduce
```bash
git clone https://github.com/AndrewsConsulting/numpre && cd numpre
pip3 install numpy matplotlib
python3 stress/run.py --quick        # or the full run: python3 stress/run.py
```
This prints the report and writes `stress/report.md` and `stress/results.json`. To add a run here, save its numbers in a new dated folder with the same CSV columns, then draw the charts with `python3 benchmarks/plot.py benchmarks/<folder>`. For pretensor, run `python3 pretensor/tests/torch_compare.py`. Results from other Macs, Linux machines and GPUs are welcome as pull requests.
