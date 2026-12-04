//! The one elementwise engine every op goes through.
//!
//! `run::<N>` evaluates `out[i] = f(in_0[i], …, in_{N-1}[i])` over a broadcast
//! iteration space. Steps:
//! 1. **Coalesce** axes that are jointly contiguous in all operands, so a
//!    C-contiguous 1000×1000 array becomes one flat loop of 10⁶ (SIMD-friendly).
//! 2. Split work into rows (outer axes) × inner loop; parallelise with rayon
//!    across rows, or across chunks of a single long row.
//! 3. Inner loop has a unit-stride fast path the compiler auto-vectorises.
//!
//! Because N is a const generic, `a*b + c` can run as one fused N=3 pass with
//! zero temporaries (see `Array::zip3_with`).

use rayon::prelude::*;

/// Below this many elements, run on the calling thread. Measured on an M4:
/// waking 10 threads cost more than it saved for ~1M-element f32 ops.
pub(crate) const PAR_MIN: usize = 1 << 19;
const CHUNK: usize = 1 << 16;

/// Use rayon only when it can help: enough work AND more than one thread.
/// With a single thread, dispatching to rayon would just hand the job to a
/// worker and block the caller (a context switch per op for no gain).
#[inline]
pub(crate) fn par_ok(total: usize) -> bool {
    total >= PAR_MIN && rayon::current_num_threads() > 1
}

pub(crate) struct SendPtr<T>(pub *const T);
impl<T> Clone for SendPtr<T> { fn clone(&self) -> Self { *self } }
impl<T> Copy for SendPtr<T> {}
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

pub(crate) struct SendMut<T>(pub *mut T);
impl<T> Clone for SendMut<T> { fn clone(&self) -> Self { *self } }
impl<T> Copy for SendMut<T> {}
unsafe impl<T> Send for SendMut<T> {}
unsafe impl<T> Sync for SendMut<T> {}

pub(crate) fn c_strides(shape: &[usize]) -> Vec<isize> {
    let mut s = vec![0isize; shape.len()];
    let mut acc = 1isize;
    for i in (0..shape.len()).rev() {
        s[i] = acc;
        acc *= shape[i].max(1) as isize;
    }
    s
}

/// Merge adjacent axes contiguous in every operand; drop length-1 axes.
pub(crate) fn coalesce(shape: &[usize], strides: &[Vec<isize>]) -> (Vec<usize>, Vec<Vec<isize>>) {
    let nops = strides.len();
    let mut sh: Vec<usize> = Vec::new();
    let mut st: Vec<Vec<isize>> = vec![Vec::new(); nops];
    for ax in 0..shape.len() {
        let n = shape[ax];
        if n == 1 {
            continue;
        }
        if !sh.is_empty() {
            let ok = (0..nops).all(|o| *st[o].last().unwrap() == strides[o][ax] * n as isize);
            if ok {
                *sh.last_mut().unwrap() *= n;
                for o in 0..nops {
                    *st[o].last_mut().unwrap() = strides[o][ax];
                }
                continue;
            }
        }
        sh.push(n);
        for o in 0..nops {
            st[o].push(strides[o][ax]);
        }
    }
    if sh.is_empty() {
        sh.push(1);
        for s in st.iter_mut() {
            s.push(1);
        }
    }
    (sh, st)
}

#[inline(always)]
unsafe fn inner<T: Copy, O, const N: usize, F: Fn([T; N]) -> O>(
    out: *mut O,
    n: usize,
    p: [*const T; N],
    s: [isize; N],
    f: &F,
) {
    if s.iter().all(|&x| x == 1) {
        for j in 0..n {
            out.add(j).write(f(std::array::from_fn(|k| *p[k].add(j))));
        }
    } else if N == 2 && s[0] == 1 && s[1] == 0 {
        // broadcast: second operand is constant along this row (hoisted, vectorisable)
        let b = *p[1];
        for j in 0..n {
            out.add(j).write(f(std::array::from_fn(|k| if k == 0 { *p[0].add(j) } else { b })));
        }
    } else if N == 2 && s[0] == 0 && s[1] == 1 {
        let a = *p[0];
        for j in 0..n {
            out.add(j).write(f(std::array::from_fn(|k| if k == 0 { a } else { *p[1].add(j) })));
        }
    } else {
        for j in 0..n {
            out.add(j).write(f(std::array::from_fn(|k| *p[k].offset(j as isize * s[k]))));
        }
    }
}

/// Evaluate `f` over a broadcast space into contiguous `out` (len = prod(shape)).
///
/// # Safety
/// `bases[k]` + strides must stay inside live buffers; `out` must be valid for
/// prod(shape) writes. `out` may alias an input only at identical positions
/// (true in-place elementwise update).
pub(crate) unsafe fn run<T: Copy + Send + Sync, O: Send, const N: usize, F>(
    out: *mut O,
    shape: &[usize],
    in_strides: [Vec<isize>; N],
    bases: [*const T; N],
    f: F,
) where
    F: Fn([T; N]) -> O + Sync,
{
    let total: usize = shape.iter().product();
    if total == 0 {
        return;
    }
    let mut all: Vec<Vec<isize>> = in_strides.to_vec();
    all.push(c_strides(shape));
    let (sh, st) = coalesce(shape, &all);
    let nd = sh.len();
    let n_in = sh[nd - 1];
    let rows = total / n_in;
    let is: [isize; N] = std::array::from_fn(|k| st[k][nd - 1]);
    let ptrs: [SendPtr<T>; N] = std::array::from_fn(|k| SendPtr(bases[k]));
    let out = SendMut(out);

    let row_ptrs = |r: usize, start: usize| -> [*const T; N] {
        let mut offs = [0isize; N];
        let mut rem = r;
        for ax in (0..nd - 1).rev() {
            let i = (rem % sh[ax]) as isize;
            rem /= sh[ax];
            for k in 0..N {
                offs[k] += i * st[k][ax];
            }
        }
        std::array::from_fn(|k| ptrs[k].0.offset(offs[k] + start as isize * is[k]))
    };
    let f = &f;
    let do_seg = |r: usize, start: usize, len: usize| {
        let o = out;
        inner(o.0.add(r * n_in + start), len, row_ptrs(r, start), is, f);
    };

    if !par_ok(total) {
        for r in 0..rows {
            do_seg(r, 0, n_in);
        }
    } else if rows >= 4 * rayon::current_num_threads() {
        (0..rows).into_par_iter().for_each(|r| do_seg(r, 0, n_in));
    } else {
        let nchunks = n_in.div_ceil(CHUNK);
        (0..rows * nchunks).into_par_iter().for_each(|t| {
            let (r, c) = (t / nchunks, t % nchunks);
            let start = c * CHUNK;
            do_seg(r, start, CHUNK.min(n_in - start));
        });
    }
}
