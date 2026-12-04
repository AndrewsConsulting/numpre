//! Reductions: sum / mean / max / min over all elements or along an axis.

use rayon::prelude::*;

use crate::array::Array;
use crate::element::Element;
use crate::kernel::{c_strides, coalesce, SendPtr, PAR_MIN};

/// Sum `n` elements at stride `s`. Unit-stride path uses 8 independent
/// accumulators so the compiler can vectorise despite FP non-associativity.
#[inline]
unsafe fn sum_run<T: Element>(p: *const T, n: usize, s: isize) -> T {
    if s == 1 {
        let sl = std::slice::from_raw_parts(p, n);
        let mut acc = [T::ZERO; 8];
        let mut it = sl.chunks_exact(8);
        for c in &mut it {
            for k in 0..8 {
                acc[k] += c[k];
            }
        }
        let mut t = T::ZERO;
        for x in it.remainder() {
            t += *x;
        }
        for a in acc {
            t += a;
        }
        t
    } else {
        let mut t = T::ZERO;
        for j in 0..n {
            t += *p.offset(j as isize * s);
        }
        t
    }
}

#[inline]
unsafe fn fold_run<T: Element>(p: *const T, n: usize, s: isize, init: T, f: impl Fn(T, T) -> T) -> T {
    if s == 1 && n >= 8 {
        let sl = std::slice::from_raw_parts(p, n);
        let mut acc = [init; 8];
        let mut it = sl.chunks_exact(8);
        for c in &mut it {
            for k in 0..8 {
                acc[k] = f(acc[k], c[k]);
            }
        }
        let mut t = init;
        for a in acc {
            t = f(t, a);
        }
        for &x in it.remainder() {
            t = f(t, x);
        }
        return t;
    }
    let mut t = init;
    for j in 0..n {
        t = f(t, *p.offset(j as isize * s));
    }
    t
}

impl<T: Element> Array<T> {
    /// Reduce every element: `run(ptr, len, stride)` reduces one 1-D segment,
    /// `combine` merges partials. Parallel above `PAR_MIN` elements.
    fn reduce_all(&self, id: T, run: impl Fn(*const T, usize, isize) -> T + Sync, combine: impl Fn(T, T) -> T + Sync + Send) -> T {
        let total = self.size();
        if total == 0 {
            return id;
        }
        let (sh, st) = coalesce(&self.shape, &[self.strides.clone()]);
        let st = &st[0];
        let nd = sh.len();
        let n_in = sh[nd - 1];
        let rows = total / n_in;
        let base = SendPtr(self.base_ptr());
        let row_ptr = |r: usize| {
            let mut off = 0isize;
            let mut rem = r;
            for ax in (0..nd - 1).rev() {
                off += (rem % sh[ax]) as isize * st[ax];
                rem /= sh[ax];
            }
            let b = base;
            unsafe { b.0.offset(off) }
        };
        let s = st[nd - 1];
        if total < PAR_MIN {
            (0..rows).fold(id, |acc, r| combine(acc, run(row_ptr(r), n_in, s)))
        } else if rows >= 4 * rayon::current_num_threads() {
            (0..rows).into_par_iter().map(|r| run(row_ptr(r), n_in, s)).reduce(|| id, &combine)
        } else {
            const CH: usize = 1 << 14;
            let nch = n_in.div_ceil(CH);
            (0..rows * nch)
                .into_par_iter()
                .map(|t| {
                    let (r, c) = (t / nch, t % nch);
                    let p = unsafe { row_ptr(r).offset((c * CH) as isize * s) };
                    run(p, CH.min(n_in - c * CH), s)
                })
                .reduce(|| id, &combine)
        }
    }

    pub fn sum(&self) -> T {
        self.reduce_all(T::ZERO, |p, n, s| unsafe { sum_run(p, n, s) }, |a, b| a + b)
    }
    pub fn mean(&self) -> f64 {
        self.sum().to_f64() / self.size() as f64
    }
    pub fn max(&self) -> T {
        assert!(self.size() > 0, "max of empty array");
        let first = self.base_ptr();
        let id = unsafe { *first };
        let f = |a: T, b: T| if b > a { b } else { a };
        self.reduce_all(id, move |p, n, s| unsafe { fold_run(p, n, s, *p, f) }, f)
    }
    pub fn min(&self) -> T {
        assert!(self.size() > 0, "min of empty array");
        let id = unsafe { *self.base_ptr() };
        let f = |a: T, b: T| if b < a { b } else { a };
        self.reduce_all(id, move |p, n, s| unsafe { fold_run(p, n, s, *p, f) }, f)
    }

    /// Reduce along `axis`. Picks a cache-friendly strategy from the strides:
    /// * axis has the smallest stride → reduce each contiguous run directly;
    /// * otherwise → combine whole slabs `out = combine(out, self[.., k, ..])`
    ///   (row-wise streaming, vectorised, no strided gathers).
    fn reduce_axis(
        &self,
        axis: usize,
        run: impl Fn(*const T, usize, isize) -> T + Sync,
        combine: impl Fn(T, T) -> T + Sync + Copy,
    ) -> Array<T> {
        assert!(axis < self.ndim());
        let n = self.shape[axis];
        let mut out_shape = self.shape.clone();
        out_shape.remove(axis);
        let s_ax = self.strides[axis].unsigned_abs();
        let innermost = self
            .strides
            .iter()
            .zip(&self.shape)
            .enumerate()
            .all(|(i, (s, &len))| i == axis || len <= 1 || s.unsigned_abs() >= s_ax);

        if innermost || n == 0 {
            let mut perm: Vec<usize> = (0..self.ndim()).filter(|&i| i != axis).collect();
            perm.push(axis);
            let v = self.permute(&perm);
            let outer_strides = v.strides[..v.ndim() - 1].to_vec();
            let s = self.strides[axis];
            let base = SendPtr(v.base_ptr());
            let m: usize = out_shape.iter().product();
            let cs = c_strides(&out_shape);
            let mut out = unsafe { Array::<T>::uninit(&out_shape) };
            let o = out.as_mut_slice();
            let job = |(r, dst): (usize, &mut T)| {
                let mut off = 0isize;
                for (ax, &c) in cs.iter().enumerate() {
                    off += ((r as isize / c) % out_shape[ax] as isize) * outer_strides[ax];
                }
                let b = base;
                *dst = run(unsafe { b.0.offset(off) }, n, s);
            };
            if m * n >= PAR_MIN {
                o.par_iter_mut().enumerate().for_each(job);
            } else {
                o.iter_mut().enumerate().for_each(job);
            }
            out
        } else {
            let first = self.index_axis(axis, 0);
            let mut out = first.copy();
            if first.is_contiguous() {
                // Every slab is a contiguous run: stream slab k into out with a plain loop.
                let sa = self.strides[axis];
                let base = SendPtr(first.base_ptr());
                let m = out.size();
                let o = out.as_mut_slice();
                let job = |(c, chunk): (usize, &mut [T])| {
                    let b = base;
                    for k in 1..n {
                        let src = unsafe { std::slice::from_raw_parts(b.0.offset(k as isize * sa + (c * 4096) as isize), chunk.len()) };
                        for (x, &y) in chunk.iter_mut().zip(src) {
                            *x = combine(*x, y);
                        }
                    }
                };
                if m * n >= PAR_MIN {
                    o.par_chunks_mut(4096).enumerate().for_each(job);
                } else {
                    o.chunks_mut(4096).enumerate().for_each(job);
                }
            } else {
                for k in 1..n {
                    out.zip_mut_with(&self.index_axis(axis, k), combine);
                }
            }
            out
        }
    }

    pub fn sum_axis(&self, axis: usize) -> Array<T> {
        self.reduce_axis(axis, |p, n, s| unsafe { sum_run(p, n, s) }, |a, b| a + b)
    }
    pub fn max_axis(&self, axis: usize) -> Array<T> {
        assert!(self.shape[axis] > 0, "max of empty axis");
        let f = |a: T, b: T| if b > a { b } else { a };
        self.reduce_axis(axis, move |p, n, s| unsafe { fold_run(p, n, s, *p, f) }, f)
    }
    pub fn min_axis(&self, axis: usize) -> Array<T> {
        assert!(self.shape[axis] > 0, "min of empty axis");
        let f = |a: T, b: T| if b < a { b } else { a };
        self.reduce_axis(axis, move |p, n, s| unsafe { fold_run(p, n, s, *p, f) }, f)
    }

    pub fn mean_axis(&self, axis: usize) -> Array<f64> {
        let n = self.shape[axis] as f64;
        self.sum_axis(axis).map(move |x| x.to_f64() / n)
    }
}
