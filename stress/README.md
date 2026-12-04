# numri vs NumPy stress suite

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
| matmul | 256²–2048² and 1×4096 matrix–vector |
| memory | hot-loop temporaries: system allocations vs pool reuse; peak RSS |

## Fairness rules
- **Identical weights** for the transformer; the run fails if logits differ (relative error > 1e-3).
- NumPy is written the way an experienced NumPy user would write it (batched head matmul, broadcasting).
- NumPy elementwise ops run on 1 core, so **the 1-core numri column is the like-for-like comparison**. The all-cores column shows what numri adds through parallelism.
- NumPy's matmul uses a tuned BLAS library: **Apple Accelerate on Mac**, OpenBLAS on Linux. numri's GEMM is plain Rust. Expect NumPy to win matmul-heavy workloads until numri adds an Accelerate backend.

## Sample result (2-core Linux cloud VM, `--quick`; not a Mac)
- Correctness: max relative logit error 1.15e-6, 100% top-1 agreement.
- On 1 core, numri was faster on 11 of 25 workloads. It won on:
  - fused elementwise (1.7×);
  - small-array overhead (2.3×);
  - reductions (1.1–1.3×);
  - broadcasting (1.2–1.4×).
- It lost on:
  - matmul and prefill (0.3–0.4×, because of BLAS);
  - `exp` (0.5×, because NumPy uses SIMD math functions).
- On all cores it was ahead on most non-matmul workloads.
- Peak memory for the whole suite: NumPy 465 MB, numri 384 MB.

Run it on your Mac to get your own numbers; Apple Accelerate will make NumPy's matmul even stronger there.
