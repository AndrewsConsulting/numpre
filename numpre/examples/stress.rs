//! numpre side of the numpre-vs-NumPy stress suite. Normally launched by
//! `python3 stress/run.py`; prints one JSON object per line.
//!
//!   cargo run --release --example stress -- <weights_dir> [--quick] [--only NAME]
use std::collections::HashMap;
use std::time::Instant;

use numpre::{pool_stats, reset_pool_stats, Array, Sl};

type A = Array<f32>;

fn best<F: FnMut()>(reps: usize, mut f: F) -> f64 {
    f();
    let mut b = f64::MAX;
    for _ in 0..reps {
        let t = Instant::now();
        f();
        b = b.min(t.elapsed().as_secs_f64());
    }
    b * 1e3
}

fn emit(name: &str, ms: f64, extra: &str) {
    println!("{{\"lib\":\"numpre\",\"name\":\"{name}\",\"ms\":{ms:.4}{extra}}}");
}

fn max_rss_mb() -> f64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    let v = ru.ru_maxrss as f64;
    if cfg!(target_os = "macos") { v / 1e6 } else { v / 1e3 } // bytes on macOS, KiB on Linux
}

// ---------------------------------------------------------------- transformer

struct Cfg {
    t: usize,
    d: usize,
    h: usize,
    kv: usize,
    hd: usize,
    layers: usize,
    vocab: usize,
}

fn load(dir: &str) -> (Cfg, HashMap<String, A>, Vec<usize>) {
    let raw = std::fs::read(format!("{dir}/weights.bin")).expect("weights.bin");
    let all: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut w = HashMap::new();
    let mut cfg = HashMap::new();
    let mut tokens = Vec::new();
    for line in std::fs::read_to_string(format!("{dir}/manifest.txt")).unwrap().lines() {
        let p: Vec<&str> = line.split_whitespace().collect();
        match p[0] {
            "cfg" => {
                cfg.insert(p[1].to_string(), p[2].parse::<usize>().unwrap());
            }
            "tokens" => tokens = p[1].split(',').map(|s| s.parse().unwrap()).collect(),
            name => {
                let (r, c, off): (usize, usize, usize) = (p[1].parse().unwrap(), p[2].parse().unwrap(), p[3].parse().unwrap());
                let shape: Vec<usize> = if r == 1 { vec![c] } else { vec![r, c] };
                w.insert(name.to_string(), A::from_slice(&all[off..off + r * c], &shape));
            }
        }
    }
    let g = |k: &str| cfg[k];
    (Cfg { t: g("t"), d: g("d"), h: g("h"), kv: g("kv"), hd: g("hd"), layers: g("layers"), vocab: g("vocab") }, w, tokens)
}

/// RMSNorm over the last axis; scale and weight applied in one fused pass.
fn rmsnorm(x: &A, w: &A, d: usize) -> A {
    let ms = (x * x).sum_axis(1);
    let r = ms.map(move |v| 1.0 / (v / d as f32 + 1e-5).sqrt()).reshape(&[x.shape()[0], 1]);
    A::zip3_with(x, &r, w, |a, b, c| a * b * c)
}

fn embed(w: &HashMap<String, A>, tokens: &[usize], d: usize) -> A {
    let e = w["embed"].as_slice().unwrap();
    let mut v = Vec::with_capacity(tokens.len() * d);
    for &t in tokens {
        v.extend_from_slice(&e[t * d..(t + 1) * d]);
    }
    A::from_vec(v, &[tokens.len(), d])
}

/// Full-sequence forward (prefill): x [T, D] -> logits [T, V].
fn prefill(c: &Cfg, w: &HashMap<String, A>, tokens: &[usize]) -> A {
    let (t, hd) = (tokens.len(), c.hd);
    let rep = c.h / c.kv;
    let scale = 1.0 / (hd as f32).sqrt();
    // causal mask, built once
    let mut m = vec![0f32; t * t];
    for i in 0..t {
        for j in i + 1..t {
            m[i * t + j] = f32::NEG_INFINITY;
        }
    }
    let mask = A::from_vec(m, &[t, t]);
    let mut x = embed(w, tokens, c.d);
    for l in 0..c.layers {
        let g = |n: &str| &w[&format!("l{l}.{n}")];
        let h = rmsnorm(&x, g("norm1"), c.d);
        let (q, k, v) = (h.matmul(g("wq")), h.matmul(g("wk")), h.matmul(g("wv")));
        let wo = g("wo");
        // Σ_h softmax(q_h k_hᵀ) v_h · Wo[h] — heads are zero-copy column views,
        // so no concatenation buffer is ever materialised.
        let mut att_out = A::zeros(&[t, c.d]);
        for head in 0..c.h {
            let kvh = head / rep;
            let cols = |i: usize| Sl::r((i * hd) as isize, ((i + 1) * hd) as isize);
            let qh = q.slice(&[Sl::All, cols(head)]);
            let kh = k.slice(&[Sl::All, cols(kvh)]);
            let vh = v.slice(&[Sl::All, cols(kvh)]);
            let s = A::zip_with(&qh.matmul(&kh.t()), &mask, move |a, b| a * scale + b);
            let mx = s.max_axis(1).reshape(&[t, 1]);
            let e = A::zip_with(&s, &mx, |a, b| (a - b).exp());
            let z = e.sum_axis(1).reshape(&[t, 1]);
            let p = A::zip_with(&e, &z, |a, b| a / b);
            let wo_h = wo.slice(&[cols(head)]);
            att_out += &p.matmul(&vh).matmul(&wo_h);
        }
        x += &att_out;
        let h = rmsnorm(&x, g("norm2"), c.d);
        let act = A::zip_with(&h.matmul(g("wgate")), &h.matmul(g("wup")), |a, b| a / (1.0 + (-a).exp()) * b);
        x += &act.matmul(g("wdown"));
    }
    rmsnorm(&x, &w["norm"], c.d).matmul(&w["lm_head"])
}

/// Decode-shaped workload: one token through every weight matrix (matrix–vector
/// products; attention over the cache omitted). This is the memory-bandwidth-bound
/// shape of token-by-token generation.
fn decode_step(c: &Cfg, w: &HashMap<String, A>, token: usize) -> A {
    let mut x = embed(w, &[token], c.d);
    for l in 0..c.layers {
        let g = |n: &str| &w[&format!("l{l}.{n}")];
        let h = rmsnorm(&x, g("norm1"), c.d);
        let q = h.matmul(g("wq"));
        let _k = h.matmul(g("wk"));
        let _v = h.matmul(g("wv"));
        x += &q.matmul(g("wo"));
        let h = rmsnorm(&x, g("norm2"), c.d);
        let act = A::zip_with(&h.matmul(g("wgate")), &h.matmul(g("wup")), |a, b| a / (1.0 + (-a).exp()) * b);
        x += &act.matmul(g("wdown"));
    }
    rmsnorm(&x, &w["norm"], c.d).matmul(&w["lm_head"])
}

// ---------------------------------------------------------------- main

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args.get(1).expect("usage: stress <weights_dir> [--quick] [--only NAME]").clone();
    let quick = args.iter().any(|a| a == "--quick");
    let only = args.iter().position(|a| a == "--only").map(|i| args[i + 1].clone());
    let run = |n: &str| only.as_deref().map(|o| n.starts_with(o)).unwrap_or(true);
    let reps = if quick { 2 } else { 5 };
    println!("{{\"lib\":\"numpre\",\"info\":\"threads\",\"value\":{}}}", rayon::current_num_threads());
    let backend = if numpre::blas_enabled() { if cfg!(target_os = "macos") { "Apple Accelerate" } else { "system BLAS" } } else { "pure Rust" };
    println!("{{\"lib\":\"numpre\",\"info\":\"matmul_backend\",\"value\":\"{backend}\"}}");
    let math = if numpre::accel_enabled() { "Apple Accelerate vForce" } else { "portable Rust" };
    println!("{{\"lib\":\"numpre\",\"info\":\"math_backend\",\"value\":\"{math}\"}}");

    if run("transformer") {
        let (c, w, tokens) = load(&dir);
        let logits = prefill(&c, &w, &tokens);
        assert_eq!(logits.shape(), &[c.t, c.vocab]);
        let bytes: Vec<u8> = logits.to_vec().iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(format!("{dir}/numpre_logits.bin"), bytes).unwrap();
        emit("transformer prefill (T tokens, full model)", best(reps, || { std::hint::black_box(prefill(&c, &w, &tokens)); }), "");
        let n_dec = 16;
        emit(
            "transformer decode-shaped (16 tokens, matvec)",
            best(reps, || {
                for i in 0..n_dec {
                    std::hint::black_box(decode_step(&c, &w, tokens[i % tokens.len()]));
                }
            }),
            "",
        );
        reset_pool_stats();
        let _ = prefill(&c, &w, &tokens);
        let s = pool_stats();
        emit("transformer prefill: allocations", 0.0, &format!(",\"fresh\":{},\"reused\":{}", s.fresh_allocs, s.reused));
    }

    let sizes: &[usize] = if quick { &[10_000, 1_000_000, 10_000_000] } else { &[10_000, 1_000_000, 10_000_000, 50_000_000] };
    if run("elementwise") {
        for &n in sizes {
            let a = A::linspace(0.0, 1.0, n);
            let b = A::linspace(1.0, 2.0, n);
            let cc = A::linspace(2.0, 3.0, n);
            emit(&format!("elementwise a*b+c n={n} (operators)"), best(reps, || { std::hint::black_box((&a * &b) + &cc); }), "");
            emit(&format!("elementwise a*b+c n={n} (fused)"), best(reps, || { std::hint::black_box(A::zip3_with(&a, &b, &cc, |x, y, z| x * y + z)); }), "");
            emit(&format!("elementwise exp(sqrt(a))*2 n={n}"), best(reps, || { std::hint::black_box(a.map(|x| x.sqrt().exp() * 2.0)); }), "");
            emit(&format!("math exp(a) n={n}"), best(reps, || { std::hint::black_box(a.exp()); }), "");
            emit(&format!("math tanh(a) n={n}"), best(reps, || { std::hint::black_box(a.tanh()); }), "");
        }
    }
    if run("small") {
        let x = A::linspace(0.0, 1.0, 64);
        let iters = 100_000;
        emit("small arrays: 100k x ((x*2+1).sum()) on 64 elems", best(reps.min(3), || {
            let mut acc = 0f32;
            for _ in 0..iters {
                acc += ((&x * 2.0) + 1.0).sum();
            }
            std::hint::black_box(acc);
        }), "");
    }
    let big = if quick { 2048 } else { 4096 };
    if run("reduce") {
        let m = A::linspace(0.0, 1.0, big * big).reshape(&[big, big]);
        emit(&format!("sum all {big}x{big}"), best(reps, || { std::hint::black_box(m.sum()); }), "");
        emit(&format!("sum axis0 {big}x{big}"), best(reps, || { std::hint::black_box(m.sum_axis(0)); }), "");
        emit(&format!("sum axis1 {big}x{big}"), best(reps, || { std::hint::black_box(m.sum_axis(1)); }), "");
        emit(&format!("max axis1 {big}x{big}"), best(reps, || { std::hint::black_box(m.max_axis(1)); }), "");
    }
    if run("broadcast") {
        let col = A::linspace(0.0, 1.0, big).reshape(&[big, 1]);
        let row = A::linspace(1.0, 2.0, big);
        emit(&format!("broadcast outer col*row {big}x{big}"), best(reps, || { std::hint::black_box(&col * &row); }), "");
        let m = A::linspace(0.0, 1.0, big * big).reshape(&[big, big]);
        emit(&format!("broadcast m - row {big}x{big}"), best(reps, || { std::hint::black_box(&m - &row); }), "");
        emit(&format!("transpose add m + m.T {big}x{big}"), best(reps, || { std::hint::black_box(&m + &m.t()); }), "");
    }
    if run("views") {
        let m = A::linspace(0.0, 1.0, big * big).reshape(&[big, big]);
        emit("views: 100k slice+transpose+reshape", best(reps, || {
            for i in 0..100_000usize {
                let s = m.slice(&[Sl::r((i % 100) as isize, 1000), Sl::step(0, None, 2)]);
                std::hint::black_box(s.t());
                std::hint::black_box(m.reshape(&[big / 2, big * 2]));
            }
        }), "");
    }
    if run("matmul") {
        let sz: &[usize] = if quick { &[256, 512, 1024] } else { &[256, 512, 1024, 2048] };
        for &s in sz {
            let x = A::linspace(-1.0, 1.0, s * s).reshape(&[s, s]);
            let ms = best(reps.min(3), || { std::hint::black_box(x.matmul(&x)); });
            emit(&format!("matmul {s}x{s}"), ms, &format!(",\"gflops\":{:.2}", 2.0 * (s as f64).powi(3) / ms / 1e6));
        }
        let k = 4096;
        let v = A::linspace(-1.0, 1.0, k).reshape(&[1, k]);
        let wm = A::linspace(-1.0, 1.0, k * k).reshape(&[k, k]);
        emit("matvec 1x4096 @ 4096x4096", best(reps, || { std::hint::black_box(v.matmul(&wm)); }), "");
    }
    if run("memory") {
        let x = A::linspace(0.0, 1.0, 1_000_000);
        reset_pool_stats();
        let ms = best(1, || {
            for _ in 0..200 {
                std::hint::black_box(((&x * 2.0) + 1.0).sum());
            }
        });
        let s = pool_stats();
        emit("hot loop 200x (x*2+1).sum() on 1M", ms, &format!(",\"fresh\":{},\"reused\":{}", s.fresh_allocs, s.reused));
    }
    println!("{{\"lib\":\"numpre\",\"info\":\"peak_rss_mb\",\"value\":{:.1}}}", max_rss_mb());
}
