//! Apple Accelerate **vForce** for elementwise math on macOS.
//!
//! `exp`, `ln`, `sqrt` and `tanh` on contiguous f32/f64 arrays call Apple's
//! hand-tuned NEON routines (`vvexpf`, `vvlogf`, …). Large arrays are split
//! into chunks processed on all cores, so Mac users get Apple's per-core speed
//! *and* numpre's parallelism. On by default on macOS; `NUMPRE_NO_ACCEL=1`
//! turns it off for comparisons. On other systems these methods use portable
//! Rust (the `vforce-shim` feature links a test stand-in so the same code path
//! can be verified on Linux).

#![allow(dead_code, unused_imports, unused_variables)]

use std::any::TypeId;
use std::os::raw::c_int;
use std::sync::OnceLock;

use rayon::prelude::*;

use crate::array::Array;
use crate::element::Element;
use crate::kernel::{par_ok, SendMut, SendPtr};

pub(crate) const ENABLED: bool = cfg!(any(target_os = "macos", feature = "vforce-shim"));

#[cfg(any(target_os = "macos", feature = "vforce-shim"))]
#[cfg_attr(target_os = "macos", link(name = "Accelerate", kind = "framework"))]
extern "C" {
    fn vvexpf(y: *mut f32, x: *const f32, n: *const c_int);
    fn vvexp(y: *mut f64, x: *const f64, n: *const c_int);
    fn vvlogf(y: *mut f32, x: *const f32, n: *const c_int);
    fn vvlog(y: *mut f64, x: *const f64, n: *const c_int);
    fn vvsqrtf(y: *mut f32, x: *const f32, n: *const c_int);
    fn vvsqrt(y: *mut f64, x: *const f64, n: *const c_int);
    fn vvtanhf(y: *mut f32, x: *const f32, n: *const c_int);
    fn vvtanh(y: *mut f64, x: *const f64, n: *const c_int);
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Fun {
    Exp,
    Ln,
    Sqrt,
    Tanh,
}

pub(crate) fn active() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| ENABLED && std::env::var_os("NUMPRE_NO_ACCEL").is_none())
}

const CHUNK: usize = 1 << 15;

#[cfg(any(target_os = "macos", feature = "vforce-shim"))]
unsafe fn call(f: Fun, f32_: bool, y: *mut u8, x: *const u8, n: usize) {
    let n = n as c_int;
    match (f, f32_) {
        (Fun::Exp, true) => vvexpf(y as _, x as _, &n),
        (Fun::Exp, false) => vvexp(y as _, x as _, &n),
        (Fun::Ln, true) => vvlogf(y as _, x as _, &n),
        (Fun::Ln, false) => vvlog(y as _, x as _, &n),
        (Fun::Sqrt, true) => vvsqrtf(y as _, x as _, &n),
        (Fun::Sqrt, false) => vvsqrt(y as _, x as _, &n),
        (Fun::Tanh, true) => vvtanhf(y as _, x as _, &n),
        (Fun::Tanh, false) => vvtanh(y as _, x as _, &n),
    }
}

/// Apply `f` through vForce, or return None (caller falls back to Rust).
pub(crate) fn apply<T: Element>(f: Fun, x: &Array<T>) -> Option<Array<T>> {
    if !active() || !x.is_contiguous() {
        return None;
    }
    let is_f32 = TypeId::of::<T>() == TypeId::of::<f32>();
    if !is_f32 && TypeId::of::<T>() != TypeId::of::<f64>() {
        return None;
    }
    let n = x.size();
    let mut out = unsafe { Array::<T>::uninit(x.shape()) };
    if n == 0 {
        return Some(out);
    }
    let sz = std::mem::size_of::<T>();
    let (src, dst) = (SendPtr(x.data_ptr() as *const u8), SendMut(out.as_mut_slice().as_mut_ptr() as *mut u8));
    let job = |c: usize| {
        let (s, d) = (src, dst);
        let start = c * CHUNK;
        let len = CHUNK.min(n - start);
        #[cfg(any(target_os = "macos", feature = "vforce-shim"))]
        unsafe {
            call(f, is_f32, d.0.add(start * sz), s.0.add(start * sz), len)
        };
        #[cfg(not(any(target_os = "macos", feature = "vforce-shim")))]
        let _ = (s, d, start, len);
    };
    let chunks = n.div_ceil(CHUNK);
    if par_ok(n) {
        (0..chunks).into_par_iter().for_each(job);
    } else {
        (0..chunks).for_each(job);
    }
    Some(out)
}
