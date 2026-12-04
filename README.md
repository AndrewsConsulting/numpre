# numpre — NumPy-style arrays, native to Rust

A working prototype of a NumPy-like core in Rust, with a Python module that
shares memory with NumPy in both directions (no copies).

[![crates.io](https://img.shields.io/crates/v/numpre.svg)](https://crates.io/crates/numpre)

```bash
cargo add numpre
```

## What's built (v0.2)

| Area | What it does |
|---|---|
| Memory | 64-byte-aligned buffers; per-thread **size-class pool** (≤25% slack) recycles temporaries |
| Views | `slice`, `t`/`permute`, `flip`, `reshape`, `broadcast_to` are O(1) and allocate nothing |
| Safety | **Copy-on-write**: writing to a shared buffer copies it first, so one view can't change another by accident (NumPy allows that) |
| Kernel engine | One const-generic N-ary broadcast kernel: merges contiguous axes → SIMD-friendly inner loop → rayon parallelism |
| Fusion | `zip3_with` / `numpre.fma` computes `a*b+c` in **one pass with no temporary arrays** |
| Reductions | `sum/mean/max/min`, plus `sum_axis/max_axis/min_axis` with a cache-friendly strategy chosen from the strides |
| Math | `exp`, `ln`, `sqrt`, `tanh` (Apple Accelerate vForce on macOS) |
| Linalg | `matmul`: Apple Accelerate on macOS, optional system BLAS (`--features blas`), otherwise a blocked parallel Rust GEMM. Strided and transposed views are read in place |
| Dtypes | f32, f64, i32, i64, u8 (Rust); f64 (Python) |
| Python | `numpre.asarray(np_array)` → zero-copy; `np.asarray(numpre_array)` → zero-copy (read-only); releases the GIL during kernels |

## Apple Silicon advantage (automatic on any Mac)
Nothing to configure: on macOS, numpre switches these on by itself.

| Feature | What it does | Turn off to compare |
|---|---|---|
| **Accelerate GEMM** | f32/f64 `matmul` runs on Apple's BLAS, which uses the M-series matrix units. Sliced and transposed views are passed without copying | `NUMPRE_NO_BLAS=1` |
| **Accelerate vForce math** | `exp`, `ln`, `sqrt`, `tanh` use Apple's tuned NEON routines, split across all cores | `NUMPRE_NO_ACCEL=1` |
| **ARM-native min/max** | reductions compile to single FMAXNM/FMINNM vector instructions | — |
| **Zero-copy NumPy interop** | NumPy ↔ numpre share one buffer, with no copies in either direction | — |

Check from Rust with `numpre::blas_enabled()` / `numpre::accel_enabled()`, or from Python with `numpre.backends()`.

## Benchmarks — measured on Apple M4
**Full results, charts and raw data: [BENCHMARKS.md](BENCHMARKS.md).**

![Time per workload: NumPy vs numpre on Apple M4](benchmarks/m4-2026-12-04/times.svg)

MacBook Air M4, 10 threads, macOS 26.6, NumPy 2.5.2 using Accelerate, float32.
Command: `python3 stress/run.py --quick`. Best of N runs; speed-up = NumPy time ÷ numpre time (higher is better for numpre).
Raw output is reproducible with the command above.

- **Correctness:** a 19.7M-parameter transformer gave identical outputs in both libraries (max relative error 5.8e-7, 100% top-1 agreement).
- **Peak memory** for the whole suite: numpre 480 MB, NumPy 561 MB.
- numpre was at least 5% faster (speed-up ≥ 1.05×) on **17 of 31 workloads on 1 core** and on **27 of 31 with all cores**. On all cores the four exceptions are within 6% of NumPy: the three matmul sizes (0.94–0.97×, both libraries use Accelerate) and the full-sequence transformer (0.99×, dominated by matmul).

| Workload | NumPy ms | numpre ms, all cores | speed-up, all cores | speed-up, 1 core |
|---|---:|---:|---:|---:|
| `exp(a)`, 10M | 24.01 | 1.38 | **17.4×** | 3.07× |
| `exp(a)`, 1M | 2.40 | 0.13 | **18.2×** | 2.61× |
| `tanh(a)`, 10M | 12.90 | 1.98 | **6.5×** | 1.15× |
| `exp(sqrt(a))*2` (closure), 10M | 28.12 | 3.52 | 8.0× | 1.18× |
| outer product `col * row`, 2048² | 1.32 | 0.20 | 6.5× | 3.59× |
| `sum` all, 2048² | 1.38 | 0.29 | 4.8× | 2.35× |
| `sum(axis=1)`, 2048² | 0.89 | 0.26 | 3.5× | 1.77× |
| `max(axis=1)`, 2048² | 0.70 | 0.25 | 2.8× | 0.86× |
| `a*b+c` fused, 10M | 4.39 | 1.78 | 2.5× | 1.28× |
| 100k ops on 64-element arrays | 202.0 | 82.3 | 2.5× | 2.38× |
| 100k slice / transpose / reshape | 44.1 | 24.9 | 1.8× | 1.76× |
| matrix–vector 1×4096 · 4096×4096 | 1.86 | 1.44 | 1.3× | 1.63× |
| transformer, token-by-token shape | 20.09 | 17.05 | 1.18× | 1.12× |
| transformer, full sequence | 12.14 | 12.25 | 0.99× | 0.88× |
| matmul 1024² | 2.18 | 2.25 | 0.97× | 0.99× |
| hot loop `(x*2+1).sum()`, 1M × 200 | 89.2 | 68.9 | 1.29× | 0.59× |

Honest notes:
- NumPy runs elementwise operations on a single thread; numpre uses all cores. The 1-core column is the like-for-like comparison.
- The run was on a fanless MacBook Air, so 1-core numbers vary by about ±20% between runs as it heats up.
- On Linux and Intel, NumPy's SIMD `exp`/`tanh` beat numpre's portable fallback. The maths advantage above is Mac-specific.

## Layout
```
numpre/            core crate (rayon; Accelerate on macOS)
  src/storage.rs  aligned + pooled + foreign (borrowed) storage
  src/kernel.rs   fused N-ary broadcast engine
  src/array.rs    Array<T>, views, COW
  src/reduce.rs   reductions        src/linalg.rs  GEMM
  src/blas.rs     Accelerate / CBLAS matmul   src/accel.rs  Accelerate vForce math
  tests/core.rs   integration tests     examples/stress.rs, examples/bench.rs
numpre-py/         PyO3 0.30 bindings (buffer protocol in/out) + pytest suite
numpre-llm/        from-scratch LLM inference engine (Llama / Qwen2 / SmolLM2)
pretensor/        PyTorch-style autograd + CNN library for images, built on numpre
trainer/          train a Llama-architecture model from scratch
stress/           numpre vs NumPy stress suite (one command)
```

## Build / test
```bash
cargo test --release -p numpre              # 13 integration + 1 unit + 1 doc test
python3 stress/run.py --quick              # numpre vs NumPy report
cd numpre-py && maturin develop --release && pytest python_tests   # 6 Python tests
```

## Landscape — be honest about what already exists
- **Rust arrays:** `ndarray`, `nalgebra`, `faer` (fast linear algebra), `rust-numpy` (PyO3 ↔ NumPy bridge).
- **Rust ML/tensors with GPU support:** `candle`, `burn` / CubeCL.
- **CUDA from Rust:** `cudarc` (host API), Rust-CUDA (rebooted in 2025), and since Sept 2026 **NVIDIA's official CUDA Rust** (`cuda-oxide` for SIMT kernels, `cutile-rs` for tile kernels).
- ⇒ Don't build a new CUDA compiler. The gap worth filling is a NumPy-like layer that keeps the *same* `Array` API across CPU and GPU, built on those toolchains.

## Roadmap
1. **Tiled iteration** for mixed-stride ops (`m + m.T` is only at parity on 1 core).
2. **Lazy expression graph** → fuse any chain (`(a*b+c).exp().sum()`) into one kernel (like numexpr / JAX); fixes the 1-core hot-loop gap.
3. **Faster pure-Rust GEMM** for non-Mac systems without BLAS: pack A, 8×6 register tile, explicit SIMD — or dispatch to `faer`.
4. **Metal GPU backend** on Apple Silicon. Unified memory means arrays need no copy to reach the GPU.
5. **CUDA device storage:** add `Backing::Cuda` to `Storage`. Use `cudarc` for allocation/streams and a stream-ordered caching allocator (same idea as the CPU pool). Write elementwise/reduction kernels with `cuda-oxide`. The coalesced (shape, strides) the kernel engine produces already map directly onto GPU launches.
6. **DLPack** import/export → zero-copy with PyTorch/JAX/CuPy, on both CPU and GPU.
7. Python: indexing (`__getitem__`), more dtypes, NumPy `__array_ufunc__` protocol.

## Contribution path (open source)
- Upstream small, self-contained wins first: e.g. a pooled allocator or a fused-ops RFC to `ndarray`, buffer-protocol export to `rust-numpy`.
- Keep the benchmark table reproducible: `stress/run.py` regenerates it on any machine.
