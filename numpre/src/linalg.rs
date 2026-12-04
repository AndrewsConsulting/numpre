//! Blocked, parallel GEMM (no BLAS dependency).
//!
//! C[m×n] = A[m×k] · B[k×n]. B is made contiguous once (O(1) if it already is);
//! A may be any strided view (e.g. a transpose or a column slice) — read in
//! place, no copy.
//!
//! Work is split into independent C tiles (row band × column panel) so that
//! every core stays busy even when m is tiny (m = 1 is matrix–vector, the
//! shape of token-by-token LLM inference). Inside a tile: KC depth panels,
//! 4-row register blocking, one streamed B row updates four C rows.

use rayon::prelude::*;

use crate::array::Array;
use crate::element::Element;
use crate::kernel::{SendMut, SendPtr};

const MC: usize = 64;
const KC: usize = 256;
const NC_MAX: usize = 512;

impl<T: Element> Array<T> {
    pub fn matmul(&self, other: &Array<T>) -> Array<T> {
        match (self.ndim(), other.ndim()) {
            (2, 2) => {}
            (1, 1) => return Array::full(&[], self.dot(other)),
            (2, 1) => return self.matmul(&other.reshape(&[other.size(), 1])).reshape(&[self.shape[0]]),
            (1, 2) => return self.reshape(&[1, self.size()]).matmul(other).reshape(&[other.shape[1]]),
            _ => panic!("matmul supports 1-D/2-D operands"),
        }
        let (m, k) = (self.shape[0], self.shape[1]);
        let (k2, n) = (other.shape[0], other.shape[1]);
        assert_eq!(k, k2, "matmul shape mismatch {:?} x {:?}", self.shape, other.shape);
        if let Some(c) = crate::blas::gemm(self, other) {
            return c;
        }
        let b = other.contiguous();
        let bs = SendPtr(b.as_slice().unwrap().as_ptr());
        let (sa0, sa1) = (self.strides[0], self.strides[1]);
        let ap = SendPtr(self.base_ptr());
        let mut out = Array::<T>::zeros(&[m, n]);
        if m == 0 || n == 0 || k == 0 {
            return out;
        }
        let cp = SendMut(out.as_mut_slice().as_mut_ptr());

        // Tile plan: enough tiles to feed every thread, columns in multiples of 16.
        let threads = rayon::current_num_threads();
        let bands = m.div_ceil(MC);
        let want_panels = (4 * threads).div_ceil(bands).max(1);
        let nc = (n.div_ceil(want_panels).div_ceil(16) * 16).clamp(16, NC_MAX);
        let panels = n.div_ceil(nc);

        let tile = |t: usize| {
            let (bi, pj) = (t / panels, t % panels);
            let (i0, i1) = (bi * MC, ((bi + 1) * MC).min(m));
            let (j0, j1) = (pj * nc, ((pj + 1) * nc).min(n));
            let w = j1 - j0;
            let a = |i: usize, p: usize| -> T {
                let ap = ap;
                unsafe { *ap.0.offset(i as isize * sa0 + p as isize * sa1) }
            };
            // SAFETY: tiles are disjoint regions of C; B is read-only.
            let crow = |i: usize| -> &mut [T] {
                let cp = cp;
                unsafe { std::slice::from_raw_parts_mut(cp.0.add(i * n + j0), w) }
            };
            let brow = |p: usize| -> &[T] {
                let bs = bs;
                unsafe { std::slice::from_raw_parts(bs.0.add(p * n + j0), w) }
            };
            for p0 in (0..k).step_by(KC) {
                let p1 = (p0 + KC).min(k);
                let mut i = i0;
                while i + 4 <= i1 {
                    let (c0, c1, c2, c3) = (crow(i), crow(i + 1), crow(i + 2), crow(i + 3));
                    for p in p0..p1 {
                        let (a0, a1, a2, a3) = (a(i, p), a(i + 1, p), a(i + 2, p), a(i + 3, p));
                        for ((((x0, x1), x2), x3), &bv) in
                            c0.iter_mut().zip(c1.iter_mut()).zip(c2.iter_mut()).zip(c3.iter_mut()).zip(brow(p))
                        {
                            *x0 += a0 * bv;
                            *x1 += a1 * bv;
                            *x2 += a2 * bv;
                            *x3 += a3 * bv;
                        }
                    }
                    i += 4;
                }
                while i < i1 {
                    let cr = crow(i);
                    for p in p0..p1 {
                        let av = a(i, p);
                        for (x, &bv) in cr.iter_mut().zip(brow(p)) {
                            *x += av * bv;
                        }
                    }
                    i += 1;
                }
            }
        };
        let tiles = bands * panels;
        if m * n * k >= 1 << 16 && tiles > 1 && rayon::current_num_threads() > 1 {
            (0..tiles).into_par_iter().for_each(tile);
        } else {
            (0..tiles).for_each(tile);
        }
        drop(b);
        out
    }

    pub fn dot(&self, other: &Array<T>) -> T {
        assert!(self.ndim() == 1 && other.ndim() == 1 && self.size() == other.size(), "dot needs equal 1-D arrays");
        Array::zip_with(self, other, |a, b| a * b).sum()
    }
}
