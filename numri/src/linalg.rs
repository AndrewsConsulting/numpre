//! Blocked, parallel GEMM (no BLAS dependency).
//!
//! C[m×n] = A[m×k] · B[k×n]. B is made contiguous once (O(1) if it already is);
//! A may be any strided view (e.g. a transpose) — read in place, no copy.
//! Loop nest: parallel over 64-row bands of C → NC column panels → KC depth
//! panels → 4-row register block streaming one B row into 4 C rows.

use rayon::prelude::*;

use crate::array::Array;
use crate::element::Element;
use crate::kernel::SendPtr;

const MC: usize = 64;
const KC: usize = 256;
const NC: usize = 512;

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
        let b = other.contiguous();
        let bs = b.as_slice().unwrap();
        let (sa0, sa1) = (self.strides[0], self.strides[1]);
        let ap = SendPtr(self.base_ptr());
        let mut out = Array::<T>::zeros(&[m, n]);
        if m == 0 || n == 0 || k == 0 {
            return out;
        }
        let c = out.as_mut_slice();
        let a = move |i: usize, p: usize| -> T {
            let ap = ap;
            unsafe { *ap.0.offset(i as isize * sa0 + p as isize * sa1) }
        };

        let band = |(bi, cb): (usize, &mut [T])| {
            let i0 = bi * MC;
            let rows = cb.len() / n;
            for j0 in (0..n).step_by(NC) {
                let j1 = (j0 + NC).min(n);
                for p0 in (0..k).step_by(KC) {
                    let p1 = (p0 + KC).min(k);
                    let mut i = 0;
                    while i + 4 <= rows {
                        let (r0, rest) = cb[i * n..(i + 4) * n].split_at_mut(n);
                        let (r1, rest) = rest.split_at_mut(n);
                        let (r2, r3) = rest.split_at_mut(n);
                        let (c0, c1, c2, c3) = (&mut r0[j0..j1], &mut r1[j0..j1], &mut r2[j0..j1], &mut r3[j0..j1]);
                        for p in p0..p1 {
                            let (a0, a1, a2, a3) = (a(i0 + i, p), a(i0 + i + 1, p), a(i0 + i + 2, p), a(i0 + i + 3, p));
                            let br = &bs[p * n + j0..p * n + j1];
                            for ((((x0, x1), x2), x3), &bv) in
                                c0.iter_mut().zip(c1.iter_mut()).zip(c2.iter_mut()).zip(c3.iter_mut()).zip(br)
                            {
                                *x0 += a0 * bv;
                                *x1 += a1 * bv;
                                *x2 += a2 * bv;
                                *x3 += a3 * bv;
                            }
                        }
                        i += 4;
                    }
                    while i < rows {
                        let cr = &mut cb[i * n + j0..i * n + j1];
                        for p in p0..p1 {
                            let av = a(i0 + i, p);
                            for (x, &bv) in cr.iter_mut().zip(&bs[p * n + j0..p * n + j1]) {
                                *x += av * bv;
                            }
                        }
                        i += 1;
                    }
                }
            }
        };
        if m * n * k >= 1 << 18 {
            c.par_chunks_mut(MC * n).enumerate().for_each(band);
        } else {
            c.chunks_mut(MC * n).enumerate().for_each(band);
        }
        out
    }

    pub fn dot(&self, other: &Array<T>) -> T {
        assert!(self.ndim() == 1 && other.ndim() == 1 && self.size() == other.size(), "dot needs equal 1-D arrays");
        Array::zip_with(self, other, |a, b| a * b).sum()
    }
}
