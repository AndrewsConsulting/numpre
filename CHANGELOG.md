# Changelog

> **Renamed from `numri` to `numpre`** in 0.2.0. Version 0.1.0 was published on crates.io as `numri`.

## numpre 0.2.0
**Apple Silicon advantage, switched on automatically on macOS**
- `matmul` (f32/f64) uses Apple Accelerate, so it runs on the M-series matrix units. Transposed and sliced views are passed without copying. `NUMPRE_NO_BLAS=1` turns it off.
- New `exp`, `ln`, `sqrt` and `tanh` (now through Apple Accelerate vForce) run split across all cores. On an M4, `exp` measured 17–18× faster than NumPy on all cores and 2.6–3.1× on 1 core. `NUMPRE_NO_ACCEL=1` turns it off.
- On ARM, `max`/`min` reductions compile to single FMAXNM/FMINNM instructions.
- `numpre::blas_enabled()` and `numpre::accel_enabled()` report which acceleration is active.

**Everywhere**
- New `max_axis` / `min_axis`, plus a generic axis-reduction engine. Column reductions use a fast contiguous slab path.
- The `matmul` tile planner keeps every core busy for small `m` (matrix–vector).
- Optional `blas` feature links a system CBLAS (OpenBLAS, BLIS, MKL) on non-Apple systems.
- Parallel threshold raised to 512K elements. With a single thread, numpre no longer hands each op to rayon.
- Broadcast inner loops hoist constant operands (outer product about 2.5× faster on 1 core).
- The README now reports results measured on an M4 with `stress/run.py`.

## numri 0.1.0 (published under the old name)
- First release: strided zero-copy views, copy-on-write, pooled 64-byte-aligned storage, a fused N-ary broadcast kernel, reductions and a parallel Rust GEMM.
