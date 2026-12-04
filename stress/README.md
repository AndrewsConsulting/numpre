# numpre vs NumPy stress suite

One command runs the same workloads in both libraries, checks that the results
match, and writes a report.

```bash
pip3 install numpy
python3 stress/run.py --quick     # ~1 minute
python3 stress/run.py             # full sizes (50M-element arrays, 4096², 2048² matmul)
```
Output: printed table + `stress/report.md` + `stress/results.json`.

## What's tested
| Group | What it stresses |
|---|---|
| transformer prefill | full-sequence model forward: matmuls, per-head attention through zero-copy views, softmax, RMSNorm, SwiGLU |
| transformer decode-shaped | 1×D matrix–vector products through every weight matrix (memory-bandwidth bound) |
| elementwise | `a*b+c` with operators vs fused; `exp(sqrt(a))` from 10k to 50M elements |
| small arrays | per-call overhead: 100k tiny operations |
| reductions | sum / max over all elements, down columns, along rows |
| broadcasting | outer product, row broadcast, `m + m.T` (strided read) |
| views | 100k slice / transpose / reshape (should allocate nothing) |
| math | `exp(a)`, `tanh(a)` as library calls (Accelerate vForce on Mac) |
| matmul | 256²–2048² and 1×4096 matrix–vector |
| memory | hot-loop temporaries: system allocations vs pool reuse; peak RSS |

## Fairness rules
- **Identical weights** for the transformer; the run fails if logits differ (relative error > 1e-3).
- NumPy is written the way an experienced NumPy user would write it (batched head matmul, broadcasting).
- NumPy elementwise ops run on 1 core, so **the 1-core numpre column is the like-for-like comparison**. The all-cores column shows what numpre adds through parallelism.
- NumPy's matmul uses a tuned BLAS library: **Apple Accelerate on Mac**, OpenBLAS on Linux. numpre's GEMM is plain Rust. Expect NumPy to win matmul-heavy workloads until numpre adds an Accelerate backend.

## Sample result (2-core Linux cloud VM, `--quick`; not a Mac)
- Correctness: max relative logit error 1.15e-6, 100% top-1 agreement.
- On 1 core, numpre was faster on 11 of 25 workloads. It won on:
  - fused elementwise (1.7×);
  - small-array overhead (2.3×);
  - reductions (1.1–1.3×);
  - broadcasting (1.2–1.4×).
- It lost on:
  - matmul and prefill (0.3–0.4×, because of BLAS);
  - `exp` (0.5×, because NumPy uses SIMD math functions).
- On all cores it was ahead on most non-matmul workloads.
- Peak memory for the whole suite: NumPy 465 MB, numpre 384 MB.

## Measured on Apple M4 (macOS 26.6, 10 threads, NumPy 2.5.2 + Accelerate), `--quick`, before Accelerate support in numpre
- Correctness: max relative logit error 6.9e-7, 100% top-1 agreement.
- Peak memory: NumPy 561 MB, numpre 475 MB.
- On 1 core, numpre was faster on 14 of 25 workloads:
  - small arrays 2.4×; views 1.8×;
  - fused `a*b+c` 1.4–1.9×;
  - `exp(sqrt)` 1.3–1.4×;
  - sum 1.1–1.8×.
- On all cores numpre was faster on:
  - `exp(sqrt)` 3–4.5×;
  - sums 3.3–4.4×;
  - `m + m.T` 3.5×.
- numpre lost on matmul (0.02–0.13×) and so on the transformer (0.06–0.43×). NumPy's matmul runs on the M4's matrix units through Accelerate; numpre's was plain Rust.
- On all cores, numpre was slower than on 1 core for ~1M-element elementwise ops (thread start-up cost).

Fixes made in response (next run will show their effect): numpre now calls Accelerate for f32/f64 matmul on macOS. The parallel threshold went from 32K to 512K elements, and broadcast inner loops hoist constant operands.
