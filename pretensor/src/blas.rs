#![allow(unused_imports, unused_mut)]
//! Direct single-precision GEMM through CBLAS on the caller's own buffers
//! (no copies). Apple Accelerate on macOS; a system libblas with the `blas`
//! feature elsewhere. `NUMPRE_NO_BLAS=1` disables it (pure-Rust fallback).

use std::os::raw::c_int;

pub(crate) fn enabled() -> bool {
    cfg!(any(target_os = "macos", feature = "blas")) && numpre::blas_enabled()
}

#[cfg(any(target_os = "macos", feature = "blas"))]
#[cfg_attr(target_os = "macos", link(name = "Accelerate", kind = "framework"))]
#[cfg_attr(not(target_os = "macos"), link(name = "blas"))]
extern "C" {
    fn cblas_sgemm(
        order: c_int, ta: c_int, tb: c_int, m: c_int, n: c_int, k: c_int,
        alpha: f32, a: *const f32, lda: c_int, b: *const f32, ldb: c_int,
        beta: f32, c: *mut f32, ldc: c_int,
    );
}

/// C[m,n] = op(A)·op(B); A is [m,k] (or [k,m] if `ta`), B is [k,n] (or [n,k] if `tb`), row-major.
#[allow(unused_variables)]
pub(crate) fn sgemm(a: &[f32], ta: bool, b: &[f32], tb: bool, m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0f32; m * n];
    #[cfg(any(target_os = "macos", feature = "blas"))]
    unsafe {
        cblas_sgemm(
            101,
            if ta { 112 } else { 111 },
            if tb { 112 } else { 111 },
            m as c_int, n as c_int, k as c_int, 1.0,
            a.as_ptr(), if ta { m } else { k } as c_int,
            b.as_ptr(), if tb { k } else { n } as c_int,
            0.0, c.as_mut_ptr(), n as c_int,
        );
    }
    c
}
