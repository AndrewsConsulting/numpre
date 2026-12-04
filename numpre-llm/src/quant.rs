//! Weight storage + matrix–vector kernels.
//!
//! Token-by-token generation is memory-bandwidth bound: every token reads
//! every weight once. So the main lever is bytes per weight:
//! * `F32`  — 4 bytes/weight, exact (reference / debugging).
//! * `Q8`   — 1 byte + a shared f32 scale per 32 weights ≈ 1.125 bytes/weight
//!            (≈3.6× less traffic). Activations are quantised the same way
//!            so the inner loop is int8×int8→int32, which ARM `sdot` / x86
//!            VNNI execute natively.

use rayon::prelude::*;

pub const QK: usize = 32;

pub enum Weight {
    F32 { w: Vec<f32>, rows: usize, cols: usize },
    Q8 { q: Vec<i8>, s: Vec<f32>, rows: usize, cols: usize },
}

/// Activation vector quantised to int8 groups of 32 (reused across matvecs).
pub struct QVec {
    pub q: Vec<i8>,
    pub s: Vec<f32>,
}

pub fn quantize_row(x: &[f32], q: &mut [i8], s: &mut [f32]) {
    for ((xg, qg), sg) in x.chunks_exact(QK).zip(q.chunks_exact_mut(QK)).zip(s.iter_mut()) {
        let amax = xg.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        *sg = d;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        for (o, &v) in qg.iter_mut().zip(xg) {
            *o = (v * id).round() as i8;
        }
    }
}

impl QVec {
    pub fn from(x: &[f32]) -> Self {
        let mut q = vec![0i8; x.len()];
        let mut s = vec![0f32; x.len() / QK];
        quantize_row(x, &mut q, &mut s);
        QVec { q, s }
    }
}

#[inline]
fn dot_q8(wq: &[i8], ws: &[f32], aq: &[i8], as_: &[f32]) -> f32 {
    let mut acc = 0f32;
    for ((wg, ag), (&sw, &sa)) in wq.chunks_exact(QK).zip(aq.chunks_exact(QK)).zip(ws.iter().zip(as_)) {
        let mut isum = 0i32;
        for k in 0..QK {
            isum += wg[k] as i32 * ag[k] as i32;
        }
        acc += isum as f32 * sw * sa;
    }
    acc
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    // 8 accumulators so the compiler can vectorise the reduction.
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    let mut t: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        t += x * y;
    }
    t
}

impl Weight {
    pub fn new(w: Vec<f32>, rows: usize, cols: usize, quantize: bool) -> Self {
        assert_eq!(w.len(), rows * cols);
        if quantize && cols % QK == 0 {
            let mut q = vec![0i8; w.len()];
            let mut s = vec![0f32; w.len() / QK];
            q.par_chunks_mut(cols).zip(s.par_chunks_mut(cols / QK)).zip(w.par_chunks(cols)).for_each(|((q, s), w)| quantize_row(w, q, s));
            Weight::Q8 { q, s, rows, cols }
        } else {
            Weight::F32 { w, rows, cols }
        }
    }
    pub fn rows(&self) -> usize {
        match self {
            Weight::F32 { rows, .. } | Weight::Q8 { rows, .. } => *rows,
        }
    }
    pub fn cols(&self) -> usize {
        match self {
            Weight::F32 { cols, .. } | Weight::Q8 { cols, .. } => *cols,
        }
    }
    pub fn bytes(&self) -> usize {
        match self {
            Weight::F32 { w, .. } => w.len() * 4,
            Weight::Q8 { q, s, .. } => q.len() + s.len() * 4,
        }
    }
    /// Copy one row out as f32 (embedding lookup).
    pub fn row(&self, r: usize, out: &mut [f32]) {
        match self {
            Weight::F32 { w, cols, .. } => out.copy_from_slice(&w[r * cols..(r + 1) * cols]),
            Weight::Q8 { q, s, cols, .. } => {
                let (q, s) = (&q[r * cols..(r + 1) * cols], &s[r * cols / QK..(r + 1) * cols / QK]);
                for (i, o) in out.iter_mut().enumerate() {
                    *o = q[i] as f32 * s[i / QK];
                }
            }
        }
    }
    /// out = W · x   (x given both as f32 and, for Q8, pre-quantised).
    pub fn matvec(&self, x: &[f32], xq: Option<&QVec>, out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.rows());
        const ROWS_PER_TASK: usize = 16;
        match self {
            Weight::F32 { w, cols, .. } => {
                out.par_chunks_mut(ROWS_PER_TASK).enumerate().for_each(|(t, o)| {
                    for (i, v) in o.iter_mut().enumerate() {
                        let r = t * ROWS_PER_TASK + i;
                        *v = dot_f32(&w[r * cols..(r + 1) * cols], x);
                    }
                });
            }
            Weight::Q8 { q, s, cols, .. } => {
                let owned;
                let xq = match xq {
                    Some(v) => v,
                    None => {
                        owned = QVec::from(x);
                        &owned
                    }
                };
                let g = cols / QK;
                out.par_chunks_mut(ROWS_PER_TASK).enumerate().for_each(|(t, o)| {
                    for (i, v) in o.iter_mut().enumerate() {
                        let r = t * ROWS_PER_TASK + i;
                        *v = dot_q8(&q[r * cols..(r + 1) * cols], &s[r * g..(r + 1) * g], &xq.q, &xq.s);
                    }
                });
            }
        }
    }
}
