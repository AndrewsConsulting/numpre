# numri — NumPy-style arrays, native to Rust

A working prototype of a NumPy-like core in Rust, with a Python module that
shares memory with NumPy in both directions (no copies).

## What's built (v0.1, all tested)

| Area | What it does |
|---|---|
| Memory | 64-byte-aligned buffers; per-thread **size-class pool** (≤25% slack) recycles temporaries |
| Views | `slice`, `t`/`permute`, `flip`, `reshape`, `broadcast_to` are O(1) and allocate nothing |
| Safety | **Copy-on-write**: writing to a shared buffer copies it first, so one view can't change another by accident (NumPy allows that) |
| Kernel engine | One const-generic N-ary broadcast kernel: merges contiguous axes → SIMD-friendly inner loop → rayon parallelism |
| Fusion | `zip3_with` / `numri.fma` computes `a*b+c` in **one pass with no temporary arrays** |
| Reductions | `sum/mean/max/min`, `sum_axis` picks a cache-friendly strategy based on strides |
| Linalg | Blocked, parallel GEMM written in Rust (no BLAS); reads transposed views in place |
| Dtypes | f32, f64, i32, i64, u8 (Rust); f64 (Python) |
| Python | `numri.asarray(np_array)` → zero-copy; `np.asarray(numri_array)` → zero-copy (read-only); releases the GIL during kernels |

## Layout
```
numri/            core crate (no unsafe-heavy deps; only rayon)
  src/storage.rs  aligned + pooled + foreign (borrowed) storage
  src/kernel.rs   fused N-ary broadcast engine
  src/array.rs    Array<T>, views, COW
  src/reduce.rs   reductions        src/linalg.rs  GEMM
  tests/core.rs   8 integration tests     examples/bench.rs
numri-py/         PyO3 0.30 bindings (buffer protocol in/out) + pytest suite
bench/numpy_bench.py   the same workloads in NumPy
```

## Build / test
```bash
cargo test --release                       # Rust: 8 integration + 1 unit + 1 doc test
cargo run --release --example bench
cd numri-py && maturin develop --release   # or: maturin build --release
pytest python_tests                        # 5 Python tests
```

## Benchmarks (2-core cloud VM, f64; best of N runs)

| Workload | NumPy 2.5.3 | numri (2 threads) | numri (1 thread) |
|---|---|---|---|
| `a*b+c`, 10M elements, operators | 33.0 ms | 18.1 ms | 39.6 ms |
| same, fused (`zip3_with` / `numri.fma`) | — | **11.6 ms** | **25.6 ms** |
| `sum`, 10M elements | 4.9 ms | 2.3 ms | 4.8 ms |
| `m + m.T`, 4000×4000 | 78 ms | 67 ms | 133 ms |
| `sum(axis=0)`, 4000×4000 | 8.6 ms | 11.2 ms | 13.1 ms |
| `sum(axis=1)`, 4000×4000 | 10.3 ms | 3.9 ms | 8.8 ms |
| matmul 1024² | **41.5 ms** (OpenBLAS) | 105.8 ms | — |
| Hot loop, 100 iterations × 2 temporaries of 8 MB | not measured (NumPy caches only tiny buffers) | **1 system allocation, 199 reused** | |

Takeaways:
- NumPy runs elementwise ops on one thread; numri uses all cores. **Compare like with like using the 1-thread column.**
- With one thread, fusion is the real gain: ~23% faster than NumPy's `a*b+c` and **no intermediate arrays**.
- Areas where numri is weaker: transposed elementwise ops (needs tiled iteration) and GEMM (~2.5× slower than OpenBLAS).
- From Python, `numri.asarray` on an 80 MB NumPy array takes ~6 µs because nothing is copied.

## Apple Silicon advantage (automatic on any Mac)
Nothing to configure: on macOS, numri switches these on by itself.

| Feature | What it does | Turn off to compare |
|---|---|---|
| **Accelerate GEMM** | f32/f64 `matmul` runs on Apple's BLAS, which uses the M-series matrix units. Sliced and transposed views are passed without copying | `NUMRI_NO_BLAS=1` |
| **Accelerate vForce math** | `exp`, `ln`, `sqrt`, `tanh` use Apple's tuned NEON routines, split across all cores | `NUMRI_NO_ACCEL=1` |
| **ARM-native min/max** | reductions compile to single FMAXNM/FMINNM vector instructions | — |
| **Unified memory + zero-copy** | NumPy ↔ numri share one buffer, with no copies in either direction | — |

Check from Rust with `numri::blas_enabled()` / `numri::accel_enabled()`, or from Python with `numri.backends()`.

Measured on an M4 (10 threads, `stress/run.py --quick`, after enabling Accelerate GEMM):
- numri was faster than NumPy on 17 of 25 workloads on 1 core.
- With all cores: transformer prefill 1.01×, decode-shaped 1.21×, `exp(sqrt)` 6–8×, outer-product broadcast 7.2×.
- Outputs matched NumPy to 5.8e-7.

## Landscape — be honest about what already exists
- **Rust arrays:** `ndarray`, `nalgebra`, `faer` (fast linear algebra), `rust-numpy` (PyO3 ↔ NumPy bridge).
- **Rust ML/tensors with GPU support:** `candle`, `burn` / CubeCL.
- **CUDA from Rust:** `cudarc` (host API), Rust-CUDA (rebooted in 2025), and since Sept 2026 **NVIDIA's official CUDA Rust** (`cuda-oxide` for SIMT kernels, `cutile-rs` for tile kernels).
- ⇒ Don't build a new CUDA compiler. The gap worth filling is a NumPy-like layer that keeps the *same* `Array` API across CPU and GPU, built on those toolchains.

## Roadmap
1. **Tiled iteration** for mixed-stride ops (closes the `m + m.T` gap).
2. **Lazy expression graph** → fuse any chain (`(a*b+c).exp().sum()`) into one kernel (like numexpr / JAX).
3. **GEMM micro-kernel**: pack A, use an 8×6 register tile, explicit SIMD via `std::simd` — or dispatch to `faer`.
4. **Device storage:** add `Backing::Cuda` to `Storage`. Use `cudarc` for allocation/streams and a stream-ordered caching allocator (same idea as the CPU pool). Write elementwise/reduction kernels with `cuda-oxide`. The coalesced (shape, strides) the kernel engine produces already map directly onto GPU launches.
5. **DLPack** import/export → zero-copy with PyTorch/JAX/CuPy, on both CPU and GPU.
6. Python: indexing (`__getitem__`), more dtypes, NumPy `__array_ufunc__` protocol.

## Contribution path (open source)
- Upstream small, self-contained wins first: e.g. a pooled allocator or a fused-ops RFC to `ndarray`, buffer-protocol export to `rust-numpy`.
- Publish `numri` on crates.io/PyPI only once the API is stable; keep the benchmark table reproducible in CI.
