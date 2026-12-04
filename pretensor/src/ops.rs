//! Differentiable operations. Each computes its output and, when needed,
//! records how to send the output's gradient back to its inputs.
//!
//! Layout is NCHW (batch, channels, height, width), like PyTorch.
//! Convolution is im2col + one large GEMM per call, and every GEMM goes through
//! numpre's `matmul`, which uses Apple Accelerate on macOS.

use numpre::Array;
use rayon::prelude::*;

use crate::tensor::Tensor;

/// C = op(A) · op(B), row-major f32. `ta`/`tb` mean A is stored [k,m] / B is [n,k].
pub(crate) fn gemm(a: &[f32], ta: bool, b: &[f32], tb: bool, m: usize, k: usize, n: usize) -> Vec<f32> {
    if crate::blas::enabled() && m * n * k > 0 && m.max(n).max(k) < i32::MAX as usize {
        return crate::blas::sgemm(a, ta, b, tb, m, k, n); // no copies: BLAS reads our buffers directly
    }
    if tb && !ta {
        return gemm_abt(a, b, m, k, n);
    }
    let aa = if ta { Array::from_slice(a, &[k, m]).t() } else { Array::from_slice(a, &[m, k]) };
    let bb = if tb { Array::from_slice(b, &[n, k]).t() } else { Array::from_slice(b, &[k, n]) };
    aa.matmul(&bb).to_vec()
}

/// C[m,n] = A[m,k] · B[n,k]ᵀ as row dot products (both operands read
/// contiguously, no transpose copy). Used when no BLAS is available; with
/// Accelerate, the BLAS call takes the transpose flag directly.
fn gemm_abt(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    #[inline]
    fn dot(x: &[f32], y: &[f32]) -> f32 {
        let mut acc = [0f32; 16];
        let (cx, cy) = (x.chunks_exact(16), y.chunks_exact(16));
        let (rx, ry) = (cx.remainder(), cy.remainder());
        for (p, q) in cx.zip(cy) {
            for l in 0..16 {
                acc[l] += p[l] * q[l];
            }
        }
        acc.iter().sum::<f32>() + rx.iter().zip(ry).map(|(p, q)| p * q).sum::<f32>()
    }
    // C is produced column-block by column-block: each task owns some B rows
    // (kept hot in cache) and computes their dot products with every A row.
    let mut ct = vec![0f32; n * m]; // C transposed, [n, m]
    ct.par_chunks_mut(m).enumerate().for_each(|(j, col)| {
        let bj = &b[j * k..(j + 1) * k];
        for (i, c) in col.iter_mut().enumerate() {
            *c = dot(&a[i * k..(i + 1) * k], bj);
        }
    });
    let mut c = vec![0f32; m * n];
    for j in 0..n {
        for i in 0..m {
            c[i * n + j] = ct[j * m + i];
        }
    }
    c
}

const PAR: usize = 1 << 15;

// ---------------------------------------------------------------- basic

/// Elementwise sum of two same-shaped tensors.
pub fn add(a: &Tensor, b: &Tensor) -> Tensor {
    assert_eq!(a.shape(), b.shape(), "add: shapes differ");
    let out: Vec<f32> = a.data().iter().zip(b.data().iter()).map(|(x, y)| x + y).collect();
    Tensor::from_op(out, a.shape(), vec![a.clone(), b.clone()], Box::new(|g| vec![Some(g.to_vec()), Some(g.to_vec())]))
}

/// Multiply every element by a constant.
pub fn scale(a: &Tensor, s: f32) -> Tensor {
    let out: Vec<f32> = a.data().iter().map(|x| x * s).collect();
    Tensor::from_op(out, a.shape(), vec![a.clone()], Box::new(move |g| vec![Some(g.iter().map(|v| v * s).collect())]))
}

pub fn relu(x: &Tensor) -> Tensor {
    let out: Vec<f32> = if x.numel() >= PAR {
        x.data().par_iter().map(|v| v.max(0.0)).collect()
    } else {
        x.data().iter().map(|v| v.max(0.0)).collect()
    };
    let mask: Vec<bool> = out.iter().map(|v| *v > 0.0).collect();
    Tensor::from_op(out, x.shape(), vec![x.clone()], Box::new(move |g| {
        vec![Some(g.iter().zip(&mask).map(|(g, m)| if *m { *g } else { 0.0 }).collect())]
    }))
}

/// [M,K] · [K,N] -> [M,N]
pub fn matmul(a: &Tensor, b: &Tensor) -> Tensor {
    let (sa, sb) = (a.shape(), b.shape());
    assert!(sa.len() == 2 && sb.len() == 2 && sa[1] == sb[0], "matmul: shapes {sa:?} x {sb:?}");
    let (m, k, n) = (sa[0], sa[1], sb[1]);
    let out = gemm(&a.data(), false, &b.data(), false, m, k, n);
    let (ac, bc) = (a.clone(), b.clone());
    Tensor::from_op(out, &[m, n], vec![a.clone(), b.clone()], Box::new(move |g| {
        let da = if ac.requires_grad() { Some(gemm(g, false, &bc.data(), true, m, n, k)) } else { None };
        let db = if bc.requires_grad() { Some(gemm(&ac.data(), true, g, false, k, m, n)) } else { None };
        vec![da, db]
    }))
}

/// Add a per-channel bias along axis 1 (works for [N,F] and [N,C,H,W]).
pub fn add_bias(x: &Tensor, b: &Tensor) -> Tensor {
    let s = x.shape().to_vec();
    let c = s[1];
    assert_eq!(b.numel(), c, "bias length {} != channels {}", b.numel(), c);
    let inner: usize = s[2..].iter().product();
    let bd = b.data().clone();
    let mut out = x.to_vec();
    out.chunks_mut(inner).enumerate().for_each(|(i, ch)| {
        let v = bd[i % c];
        ch.iter_mut().for_each(|o| *o += v);
    });
    Tensor::from_op(out, &s, vec![x.clone(), b.clone()], Box::new(move |g| {
        let mut db = vec![0f32; c];
        g.chunks(inner).enumerate().for_each(|(i, ch)| db[i % c] += ch.iter().sum::<f32>());
        vec![Some(g.to_vec()), Some(db)]
    }))
}

/// Collapse everything after the batch axis: [N, ...] -> [N, rest].
pub fn flatten(x: &Tensor) -> Tensor {
    let n = x.shape()[0];
    x.reshape(&[n, x.numel() / n])
}

// ---------------------------------------------------------------- convolution

#[derive(Clone, Copy)]
struct ConvGeom {
    n: usize,
    c: usize,
    h: usize,
    w: usize,
    kh: usize,
    kw: usize,
    stride: usize,
    pad: usize,
    oh: usize,
    ow: usize,
}

/// Unfold input patches into columns: [C*KH*KW, N*OH*OW].
fn im2col(x: &[f32], g: ConvGeom) -> Vec<f32> {
    let p = g.oh * g.ow;
    let cols_n = g.n * p;
    let rows = g.c * g.kh * g.kw;
    let mut cols = vec![0f32; rows * cols_n];
    cols.par_chunks_mut(cols_n).enumerate().for_each(|(r, row)| {
        let (ci, rem) = (r / (g.kh * g.kw), r % (g.kh * g.kw));
        let (ki, kj) = (rem / g.kw, rem % g.kw);
        for ni in 0..g.n {
            let plane = &x[(ni * g.c + ci) * g.h * g.w..(ni * g.c + ci + 1) * g.h * g.w];
            let dst = &mut row[ni * p..(ni + 1) * p];
            for oy in 0..g.oh {
                let iy = (oy * g.stride + ki) as isize - g.pad as isize;
                let d = &mut dst[oy * g.ow..(oy + 1) * g.ow];
                if iy < 0 || iy >= g.h as isize {
                    continue; // zero padding (already 0)
                }
                let src = &plane[iy as usize * g.w..(iy as usize + 1) * g.w];
                for (ox, o) in d.iter_mut().enumerate() {
                    let ix = (ox * g.stride + kj) as isize - g.pad as isize;
                    if ix >= 0 && ix < g.w as isize {
                        *o = src[ix as usize];
                    }
                }
            }
        }
    });
    cols
}

/// Fold column gradients back onto the input: inverse of `im2col` (with summation).
fn col2im(cols: &[f32], g: ConvGeom) -> Vec<f32> {
    let p = g.oh * g.ow;
    let cols_n = g.n * p;
    let mut dx = vec![0f32; g.n * g.c * g.h * g.w];
    dx.par_chunks_mut(g.h * g.w).enumerate().for_each(|(plane_idx, plane)| {
        let (ni, ci) = (plane_idx / g.c, plane_idx % g.c);
        for ki in 0..g.kh {
            for kj in 0..g.kw {
                let r = (ci * g.kh + ki) * g.kw + kj;
                let src = &cols[r * cols_n + ni * p..r * cols_n + (ni + 1) * p];
                for oy in 0..g.oh {
                    let iy = (oy * g.stride + ki) as isize - g.pad as isize;
                    if iy < 0 || iy >= g.h as isize {
                        continue;
                    }
                    for ox in 0..g.ow {
                        let ix = (ox * g.stride + kj) as isize - g.pad as isize;
                        if ix >= 0 && ix < g.w as isize {
                            plane[iy as usize * g.w + ix as usize] += src[oy * g.ow + ox];
                        }
                    }
                }
            }
        }
    });
    dx
}

/// 2-D convolution. x: [N,C,H,W], w: [O,C,KH,KW], b: [O] -> [N,O,OH,OW].
pub fn conv2d(x: &Tensor, w: &Tensor, b: Option<&Tensor>, stride: usize, pad: usize) -> Tensor {
    let (xs, ws) = (x.shape().to_vec(), w.shape().to_vec());
    assert!(xs.len() == 4 && ws.len() == 4 && xs[1] == ws[1], "conv2d: input {xs:?}, weight {ws:?}");
    assert!(stride >= 1);
    let (n, c, h, wd) = (xs[0], xs[1], xs[2], xs[3]);
    let (o, kh, kw) = (ws[0], ws[2], ws[3]);
    assert!(h + 2 * pad >= kh && wd + 2 * pad >= kw, "conv2d: kernel larger than padded input");
    let oh = (h + 2 * pad - kh) / stride + 1;
    let ow = (wd + 2 * pad - kw) / stride + 1;
    let g = ConvGeom { n, c, h, w: wd, kh, kw, stride, pad, oh, ow };
    let p = oh * ow;
    let ckk = c * kh * kw;

    let cols = im2col(&x.data(), g);
    let y = gemm(&w.data(), false, &cols, false, o, ckk, n * p); // [O, N*P]
    let bias = b.map(|b| b.to_vec());
    // reorder [O, N*P] -> [N, O, P] and add bias
    let mut out = vec![0f32; n * o * p];
    out.par_chunks_mut(p).enumerate().for_each(|(i, dst)| {
        let (ni, oi) = (i / o, i % o);
        dst.copy_from_slice(&y[oi * n * p + ni * p..oi * n * p + (ni + 1) * p]);
        if let Some(bv) = &bias {
            dst.iter_mut().for_each(|v| *v += bv[oi]);
        }
    });

    let mut parents = vec![x.clone(), w.clone()];
    if let Some(b) = b {
        parents.push(b.clone());
    }
    let (xc, wc) = (x.clone(), w.clone());
    let has_b = b.is_some();
    Tensor::from_op(out, &[n, o, oh, ow], parents, Box::new(move |gr| {
        // gradient [N,O,P] -> [O, N*P]
        let mut g2 = vec![0f32; o * n * p];
        g2.par_chunks_mut(n * p).enumerate().for_each(|(oi, row)| {
            for ni in 0..n {
                row[ni * p..(ni + 1) * p].copy_from_slice(&gr[(ni * o + oi) * p..(ni * o + oi + 1) * p]);
            }
        });
        let dw = if wc.requires_grad() { Some(gemm(&g2, false, &cols, true, o, n * p, ckk)) } else { None };
        let dx = if xc.requires_grad() {
            let dcols = gemm(&wc.data(), true, &g2, false, ckk, o, n * p);
            Some(col2im(&dcols, g))
        } else {
            None
        };
        let mut res = vec![dx, dw];
        if has_b {
            res.push(Some(g2.chunks(n * p).map(|r| r.iter().sum()).collect()));
        }
        res
    }))
}

/// Max pooling over k×k windows with the given stride. x: [N,C,H,W].
pub fn max_pool2d(x: &Tensor, k: usize, stride: usize) -> Tensor {
    let s = x.shape().to_vec();
    assert_eq!(s.len(), 4, "max_pool2d needs [N,C,H,W]");
    let (n, c, h, w) = (s[0], s[1], s[2], s[3]);
    assert!(h >= k && w >= k);
    let oh = (h - k) / stride + 1;
    let ow = (w - k) / stride + 1;
    let guard = x.data();
    let xd: &[f32] = &guard;
    let mut out = vec![0f32; n * c * oh * ow];
    let mut arg = vec![0u32; n * c * oh * ow];
    out.par_chunks_mut(oh * ow).zip(arg.par_chunks_mut(oh * ow)).enumerate().for_each(|(pi, (o, a))| {
        let plane = &xd[pi * h * w..(pi + 1) * h * w];
        for oy in 0..oh {
            for ox in 0..ow {
                let (mut best, mut bi) = (f32::NEG_INFINITY, 0usize);
                for dy in 0..k {
                    for dx in 0..k {
                        let idx = (oy * stride + dy) * w + ox * stride + dx;
                        if plane[idx] > best {
                            best = plane[idx];
                            bi = idx;
                        }
                    }
                }
                o[oy * ow + ox] = best;
                a[oy * ow + ox] = bi as u32;
            }
        }
    });
    drop(guard);
    let total = n * c * h * w;
    Tensor::from_op(out, &[n, c, oh, ow], vec![x.clone()], Box::new(move |g| {
        let mut dx = vec![0f32; total];
        dx.par_chunks_mut(h * w).enumerate().for_each(|(pi, plane)| {
            for j in 0..oh * ow {
                plane[arg[pi * oh * ow + j] as usize] += g[pi * oh * ow + j];
            }
        });
        vec![Some(dx)]
    }))
}

// ---------------------------------------------------------------- loss

/// Mean cross-entropy of logits [N,C] against class indices (softmax fused in).
pub fn cross_entropy(logits: &Tensor, targets: &[usize]) -> Tensor {
    let s = logits.shape();
    assert_eq!(s.len(), 2, "cross_entropy needs [N, classes]");
    let (n, c) = (s[0], s[1]);
    assert_eq!(targets.len(), n, "one target per row");
    let ld = logits.data();
    let mut probs = vec![0f32; n * c];
    let mut loss = 0f64;
    for i in 0..n {
        let row = &ld[i * c..(i + 1) * c];
        assert!(targets[i] < c, "target {} out of range for {} classes", targets[i], c);
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let z: f32 = row.iter().map(|v| (v - m).exp()).sum();
        for j in 0..c {
            probs[i * c + j] = (row[j] - m).exp() / z;
        }
        loss += (z.ln() + m - row[targets[i]]) as f64;
    }
    drop(ld);
    let t = targets.to_vec();
    Tensor::from_op(vec![(loss / n as f64) as f32], &[1], vec![logits.clone()], Box::new(move |g| {
        let k = g[0] / n as f32;
        let mut d = probs.clone();
        for i in 0..n {
            d[i * c + t[i]] -= 1.0;
        }
        d.iter_mut().for_each(|v| *v *= k);
        vec![Some(d)]
    }))
}

/// Class-weighted mean cross-entropy: sum_i w[t_i]·nll_i / sum_i w[t_i]
/// (same definition as PyTorch's `cross_entropy(weight=...)`). Use it to
/// make rare classes, such as malignant cases, count more in training.
pub fn cross_entropy_weighted(logits: &Tensor, targets: &[usize], weights: &[f32]) -> Tensor {
    let s = logits.shape();
    assert_eq!(s.len(), 2, "cross_entropy_weighted needs [N, classes]");
    let (n, c) = (s[0], s[1]);
    assert_eq!(targets.len(), n);
    assert_eq!(weights.len(), c, "one weight per class");
    let ld = logits.data();
    let mut probs = vec![0f32; n * c];
    let (mut loss, mut wsum) = (0f64, 0f64);
    for i in 0..n {
        let row = &ld[i * c..(i + 1) * c];
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let z: f32 = row.iter().map(|v| (v - m).exp()).sum();
        for j in 0..c {
            probs[i * c + j] = (row[j] - m).exp() / z;
        }
        let w = weights[targets[i]] as f64;
        loss += w * (z.ln() + m - row[targets[i]]) as f64;
        wsum += w;
    }
    drop(ld);
    let t = targets.to_vec();
    let w = weights.to_vec();
    let wsum = wsum.max(1e-12);
    Tensor::from_op(vec![(loss / wsum) as f32], &[1], vec![logits.clone()], Box::new(move |g| {
        let mut d = probs.clone();
        for i in 0..n {
            d[i * c + t[i]] -= 1.0;
            let k = g[0] * w[t[i]] / wsum as f32;
            d[i * c..(i + 1) * c].iter_mut().for_each(|v| *v *= k);
        }
        vec![Some(d)]
    }))
}

/// Multiple-instance pooling (MAPLE-style region selection, made trainable).
/// `logits` holds one row per tile, `tiles` rows per image: [B*T, C].
/// For each image, the `k` tiles with the highest score for class `pos`
/// (logit of `pos` minus the largest other logit) are averaged into the
/// image's logits [B, C]. Returns the pooled logits and, per image, the
/// selected tile indices (best first). Gradients flow only to selected tiles.
pub fn mil_topk(logits: &Tensor, tiles: usize, k: usize, pos: usize) -> (Tensor, Vec<Vec<usize>>) {
    let s = logits.shape();
    assert_eq!(s.len(), 2);
    let (rows, c) = (s[0], s[1]);
    assert!(rows % tiles == 0 && k >= 1 && k <= tiles && pos < c);
    let b = rows / tiles;
    let ld = logits.data();
    let score = |r: &[f32]| r[pos] - (0..c).filter(|&j| j != pos).map(|j| r[j]).fold(f32::NEG_INFINITY, f32::max);
    let mut sel = Vec::with_capacity(b);
    let mut out = vec![0f32; b * c];
    for i in 0..b {
        let mut idx: Vec<usize> = (0..tiles).collect();
        idx.sort_by(|&x, &y| score(&ld[(i * tiles + y) * c..(i * tiles + y + 1) * c]).total_cmp(&score(&ld[(i * tiles + x) * c..(i * tiles + x + 1) * c])));
        idx.truncate(k);
        for &t in &idx {
            for j in 0..c {
                out[i * c + j] += ld[(i * tiles + t) * c + j] / k as f32;
            }
        }
        sel.push(idx);
    }
    drop(ld);
    let selc = sel.clone();
    let t = Tensor::from_op(out, &[b, c], vec![logits.clone()], Box::new(move |g| {
        let mut d = vec![0f32; rows * c];
        for (i, idx) in selc.iter().enumerate() {
            for &t in idx {
                for j in 0..c {
                    d[(i * tiles + t) * c + j] += g[i * c + j] / k as f32;
                }
            }
        }
        vec![Some(d)]
    }));
    (t, sel)
}

/// Index of the largest value in each row of [N,C].
pub fn argmax_rows(t: &Tensor) -> Vec<usize> {
    let c = t.shape()[1];
    t.data().chunks(c).map(|r| r.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0).collect()
}
