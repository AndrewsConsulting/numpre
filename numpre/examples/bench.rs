//! cargo run --release --example bench
//! Prints JSON lines; compare with bench/numpy_bench.py (same workloads).
use std::time::Instant;

use numpre::{pool_stats, reset_pool_stats, Array};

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

fn main() {
    let n = 10_000_000;
    let a = Array::<f64>::linspace(0.0, 1.0, n);
    let b = Array::<f64>::linspace(1.0, 2.0, n);
    let c = Array::<f64>::linspace(2.0, 3.0, n);

    let r = |name: &str, ms: f64| println!("{{\"lib\":\"numpre\",\"op\":\"{name}\",\"ms\":{ms:.3}}}");

    r("a*b+c (operators, 1 temporary)", best(10, || { let _ = &(&a * &b) + &c; }));
    r("a*b+c (consuming ops, buffer reused)", best(10, || { let _ = (&a * &b) + &c; }));
    r("a*b+c (fused zip3_with)", best(10, || { let _ = Array::zip3_with(&a, &b, &c, |x, y, z| x * y + z); }));
    r("sum(1e7)", best(10, || { std::hint::black_box(a.sum()); }));

    let m = Array::<f64>::linspace(0.0, 1.0, 4000 * 4000).reshape(&[4000, 4000]);
    r("transpose+add 4000x4000 (m + m.T)", best(5, || { let _ = &m + &m.t(); }));
    r("sum axis0 4000x4000", best(5, || { let _ = m.sum_axis(0); }));
    r("sum axis1 4000x4000", best(5, || { let _ = m.sum_axis(1); }));

    for s in [256usize, 512, 1024] {
        let x = Array::<f64>::linspace(-1.0, 1.0, s * s).reshape(&[s, s]);
        let ms = best(3, || { let _ = x.matmul(&x); });
        r(&format!("matmul {s}"), ms);
        println!("{{\"lib\":\"numpre\",\"op\":\"matmul {s} GFLOP/s\",\"ms\":{:.2}}}", 2.0 * (s as f64).powi(3) / ms / 1e6);
    }

    // Allocation behaviour in a hot loop
    let x = Array::<f64>::ones(&[1_000_000]);
    reset_pool_stats();
    for _ in 0..100 {
        let y = &(&x * 2.0) + 1.0;
        std::hint::black_box(&y);
    }
    let s = pool_stats();
    println!(
        "{{\"lib\":\"numpre\",\"op\":\"100-iter loop: system allocs\",\"ms\":{},\"reused\":{},\"fresh_mb\":{:.1}}}",
        s.fresh_allocs, s.reused, s.fresh_bytes as f64 / 1e6
    );
}
