//! Optional BLAS backend for f32/f64 matmul.
//!
//! * **macOS:** always on. Links Apple's Accelerate framework, whose GEMM uses the
//!   M-series matrix coprocessor (the same library NumPy uses on Mac).
//! * **Elsewhere:** enable the `blas` cargo feature to link a system `libblas`
//!   exporting the standard CBLAS interface (OpenBLAS, BLIS, MKL, reference BLAS).
//!
//! Strided inputs are passed without copying when one axis is unit-stride
//! (a transposed view becomes a `Trans` flag); anything else is made contiguous.

#![allow(dead_code)]

use std::any::TypeId;
use std::os::raw::c_int;

use crate::array::Array;
use crate::element::Element;

pub(crate) const ENABLED: bool = cfg!(any(target_os = "macos", feature = "blas"));

pub(crate) fn active() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| ENABLED && std::env::var_os("NUMPRE_NO_BLAS").is_none())
}

const ROW_MAJOR: c_int = 101;
const NO_TRANS: c_int = 111;
const TRANS: c_int = 112;

#[cfg(any(target_os = "macos", feature = "blas"))]
#[cfg_attr(target_os = "macos", link(name = "Accelerate", kind = "framework"))]
#[cfg_attr(not(target_os = "macos"), link(name = "blas"))]
extern "C" {
    fn cblas_sgemm(
        order: c_int, ta: c_int, tb: c_int, m: c_int, n: c_int, k: c_int,
        alpha: f32, a: *const f32, lda: c_int, b: *const f32, ldb: c_int,
        beta: f32, c: *mut f32, ldc: c_int,
    );
    fn cblas_dgemm(
        order: c_int, ta: c_int, tb: c_int, m: c_int, n: c_int, k: c_int,
        alpha: f64, a: *const f64, lda: c_int, b: *const f64, ldb: c_int,
        beta: f64, c: *mut f64, ldc: c_int,
    );
}

/// (operand to pass, transpose flag, leading dimension) for a 2-D operand.
fn layout<T: Element>(a: &Array<T>) -> (Array<T>, c_int, c_int) {
    let (r, c) = (a.shape()[0], a.shape()[1]);
    // Strides of length-1 axes are arbitrary; normalise them first.
    let s0 = if r <= 1 { c.max(1) as isize } else { a.strides()[0] };
    let s1 = if c <= 1 { if r <= 1 { 1 } else { r as isize } } else { a.strides()[1] };
    if s1 == 1 && s0 >= c.max(1) as isize {
        (a.clone(), NO_TRANS, s0 as c_int)
    } else if s0 == 1 && s1 >= r.max(1) as isize {
        (a.clone(), TRANS, s1 as c_int)
    } else {
        (a.copy(), NO_TRANS, c.max(1) as c_int)
    }
}

/// C = A·B through CBLAS. Returns None for element types BLAS doesn't cover
/// or sizes beyond its 32-bit indices.
pub(crate) fn gemm<T: Element>(a: &Array<T>, b: &Array<T>) -> Option<Array<T>> {
    if !active() {
        return None;
    }
    let is_f32 = TypeId::of::<T>() == TypeId::of::<f32>();
    let is_f64 = TypeId::of::<T>() == TypeId::of::<f64>();
    if !(is_f32 || is_f64) {
        return None;
    }
    let (m, k, n) = (a.shape()[0], a.shape()[1], b.shape()[1]);
    if [m, k, n].iter().any(|&d| d == 0 || d > i32::MAX as usize) {
        return None;
    }
    let (a, ta, lda) = layout(a);
    let (b, tb, ldb) = layout(b);
    let mut out = Array::<T>::zeros(&[m, n]);
    let cp = out.as_mut_slice().as_mut_ptr();
    #[cfg(any(target_os = "macos", feature = "blas"))]
    unsafe {
        if is_f32 {
            cblas_sgemm(ROW_MAJOR, ta, tb, m as c_int, n as c_int, k as c_int, 1.0,
                a.data_ptr() as *const f32, lda, b.data_ptr() as *const f32, ldb, 0.0, cp as *mut f32, n as c_int);
        } else {
            cblas_dgemm(ROW_MAJOR, ta, tb, m as c_int, n as c_int, k as c_int, 1.0,
                a.data_ptr() as *const f64, lda, b.data_ptr() as *const f64, ldb, 0.0, cp as *mut f64, n as c_int);
        }
    }
    #[cfg(not(any(target_os = "macos", feature = "blas")))]
    let _ = (&a, &b, ta, tb, lda, ldb, cp);
    Some(out)
}
