use numpre::{pool_stats, Array, Sl};

fn naive_matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0; m * n];
    for i in 0..m {
        for p in 0..k {
            for j in 0..n {
                c[i * n + j] += a[i * k + p] * b[p * n + j];
            }
        }
    }
    c
}

fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= 1e-9 * (1.0 + y.abs()), "{x} vs {y}");
    }
}

#[test]
fn slicing_matches_numpy_semantics() {
    let a = Array::<f64>::arange(24).reshape(&[4, 6]);
    // a[1:3, ::2]
    let v = a.slice(&[Sl::r(1, 3), Sl::step(0, None, 2)]);
    assert_eq!(v.shape(), &[2, 3]);
    assert_eq!(v.to_vec(), vec![6., 8., 10., 12., 14., 16.]);
    // a[-1, :]
    assert_eq!(a.slice(&[Sl::Index(-1)]).to_vec(), vec![18., 19., 20., 21., 22., 23.]);
    // a[:, -2:]
    assert_eq!(a.slice(&[Sl::All, Sl::from(-2)]).to_vec(), vec![4., 5., 10., 11., 16., 17., 22., 23.]);
    // a[::-1] via flip
    assert_eq!(a.flip(0).slice(&[Sl::All, Sl::Index(0)]).to_vec(), vec![18., 12., 6., 0.]);
    // empty slice
    assert_eq!(a.slice(&[Sl::r(3, 1)]).shape(), &[0, 6]);
    assert!(v.shares_memory(&a));
}

#[test]
fn views_are_zero_copy_and_writes_are_cow() {
    numpre::reset_pool_stats();
    let a = Array::<f64>::zeros(&[1000, 1000]);
    let before = pool_stats();
    let t = a.t();
    let s = a.slice(&[Sl::r(10, 20)]);
    let r = a.reshape(&[100, 10_000]);
    let after = pool_stats();
    assert_eq!(before, after, "views must not allocate");
    assert!(t.shares_memory(&a) && s.shares_memory(&a) && r.shares_memory(&a));

    let mut w = a.clone();
    w += 1.0; // COW: `a` must not change
    assert_eq!(a.sum(), 0.0);
    assert_eq!(w.sum(), 1e6);
    assert!(!w.shares_memory(&a));

    let mut u = Array::<f64>::zeros(&[1000]);
    let p0 = u.as_slice().unwrap().as_ptr();
    u += 2.0; // unique owner: updated in place, no new buffer
    assert_eq!(u.as_slice().unwrap().as_ptr(), p0);
}

#[test]
fn broadcasting() {
    let a = Array::<f64>::arange(6).reshape(&[2, 3]);
    let row = Array::from_slice(&[10., 20., 30.], &[3]);
    let col = Array::from_slice(&[100., 200.], &[2, 1]);
    assert_eq!((&a + &row).to_vec(), vec![10., 21., 32., 13., 24., 35.]);
    assert_eq!((&a + &col).to_vec(), vec![100., 101., 102., 203., 204., 205.]);
    let outer = &col * &row; // (2,1)*(3,) -> (2,3)
    assert_eq!(outer.shape(), &[2, 3]);
    assert_eq!(outer.to_vec(), vec![1000., 2000., 3000., 2000., 4000., 6000.]);
    assert_eq!(row.broadcast_to(&[4, 3]).strides(), &[0, 1]);
}

#[test]
fn strided_ops_large_parallel_paths() {
    let n = 700;
    let a = Array::<f64>::arange(n * n).reshape(&[n, n]);
    let b = &a.t() + &a; // mixed strides, > PAR_MIN
    let av = a.to_vec();
    for &(i, j) in &[(0, 0), (3, 500), (699, 1), (350, 350)] {
        assert_eq!(b.get(&[i, j]), av[j * n + i] + av[i * n + j]);
    }
    // single long row (chunked parallel path)
    let big = Array::<f64>::ones(&[3_000_000]);
    assert_eq!((&big * 2.0).sum(), 6e6);
    // fused ternary == unfused
    let x = Array::<f64>::linspace(0.0, 1.0, 100_000);
    let f = Array::zip3_with(&x, &x, &x, |p, q, r| p * q + r);
    let u = &(&x * &x) + &x;
    close(&f.to_vec(), &u.to_vec());
}

#[test]
fn reductions() {
    let a = Array::<f64>::arange(24).reshape(&[2, 3, 4]);
    assert_eq!(a.sum(), 276.0);
    assert_eq!(a.max(), 23.0);
    assert_eq!(a.min(), 0.0);
    assert_eq!(a.sum_axis(0).to_vec(), vec![12., 14., 16., 18., 20., 22., 24., 26., 28., 30., 32., 34.]);
    assert_eq!(a.sum_axis(1).to_vec(), vec![12., 15., 18., 21., 48., 51., 54., 57.]);
    assert_eq!(a.sum_axis(2).to_vec(), vec![6., 22., 38., 54., 70., 86.]);
    // transposed input uses the other strategy
    let t = a.permute(&[2, 1, 0]);
    assert_eq!(t.sum_axis(2).to_vec(), a.sum_axis(0).t().to_vec());
    assert_eq!(t.flip(0).sum(), 276.0);
    let big = Array::<f64>::ones(&[2000, 300]);
    assert_eq!(big.sum_axis(0).to_vec(), vec![2000.0; 300]);
    assert_eq!(big.sum_axis(1).to_vec(), vec![300.0; 2000]);
}

#[test]
fn matmul_matches_naive_including_transposed_views() {
    for &(m, k, n) in &[(1, 1, 1), (5, 7, 3), (67, 129, 70), (130, 300, 600)] {
        let a = Array::<f64>::linspace(-1.0, 1.0, m * k).reshape(&[m, k]);
        let b = Array::<f64>::linspace(0.5, -2.0, k * n).reshape(&[k, n]);
        let want = naive_matmul(&a.to_vec(), &b.to_vec(), m, k, n);
        close(&a.matmul(&b).to_vec(), &want);
        // A given as a transposed view (no copy) and B as transposed view
        let at = a.t().copy().t();
        let bt = b.t().copy().t();
        close(&at.matmul(&bt).to_vec(), &want);
    }
    let i = Array::<f64>::eye(4);
    let x = Array::<f64>::arange(16).reshape(&[4, 4]);
    assert_eq!(i.matmul(&x).to_vec(), x.to_vec());
}

#[test]
fn pool_recycles_temporaries() {
    let a = Array::<f64>::ones(&[1 << 16]);
    let _ = &a * 2.0; // warm the pool
    numpre::reset_pool_stats();
    for _ in 0..50 {
        let t = &a * 2.0; // temporary dropped every iteration
        assert_eq!(t.size(), 1 << 16);
    }
    let st = pool_stats();
    assert_eq!(st.fresh_allocs, 0, "loop temporaries should be recycled: {st:?}");
    assert_eq!(st.reused, 50);
}

#[test]
fn integer_types() {
    let a = Array::<i64>::arange(10);
    assert_eq!((&a * &a).sum(), 285);
    assert_eq!(a.ge(&Array::full(&[1], 5)).to_vec().iter().map(|&x| x as i64).sum::<i64>(), 5);
}

#[test]
fn matmul_small_m_and_f32() {
    // m = 1 (matrix-vector, LLM decode shape) and odd shapes exercise the tile planner
    for &(m, k, n) in &[(1, 512, 2000), (3, 77, 1031), (130, 64, 17)] {
        let a = Array::<f64>::linspace(-1.0, 1.0, m * k).reshape(&[m, k]);
        let b = Array::<f64>::linspace(0.3, -0.7, k * n).reshape(&[k, n]);
        close(&a.matmul(&b).to_vec(), &naive_matmul(&a.to_vec(), &b.to_vec(), m, k, n));
    }
    let a = Array::<f32>::linspace(-1.0, 1.0, 64 * 96).reshape(&[64, 96]);
    let b = Array::<f32>::linspace(1.0, -1.0, 96 * 40).reshape(&[96, 40]);
    let want = naive_matmul(&a.to_vec().iter().map(|&x| x as f64).collect::<Vec<_>>(), &b.to_vec().iter().map(|&x| x as f64).collect::<Vec<_>>(), 64, 96, 40);
    for (x, y) in a.matmul(&b).to_vec().iter().zip(&want) {
        assert!((*x as f64 - y).abs() < 1e-3);
    }
}

#[test]
fn max_min_axis() {
    let a = Array::<f64>::from_slice(&[3., 9., 1., 4., 2., 8.], &[2, 3]);
    assert_eq!(a.max_axis(1).to_vec(), vec![9., 8.]);
    assert_eq!(a.max_axis(0).to_vec(), vec![4., 9., 8.]);
    assert_eq!(a.min_axis(1).to_vec(), vec![1., 2.]);
    assert_eq!(a.t().max_axis(0).to_vec(), vec![9., 8.]);
}

#[test]
fn axis0_reduction_multi_chunk() {
    // 20 x 10_000: exercises the parallel slab path across several 4096-wide chunks
    let a = Array::<f64>::arange(200_000).reshape(&[20, 10_000]);
    let s = a.sum_axis(0).to_vec();
    let m = a.max_axis(0).to_vec();
    for j in [0usize, 4095, 4096, 8191, 9999] {
        let want: f64 = (0..20).map(|i| (i * 10_000 + j) as f64).sum();
        assert_eq!(s[j], want);
        assert_eq!(m[j], (19 * 10_000 + j) as f64);
    }
}

#[test]
fn matmul_strided_views_all_layouts() {
    // column slices (leading dim > k), transposed slices, row vectors, negative strides
    let big = Array::<f64>::linspace(-1.0, 1.0, 40 * 50).reshape(&[40, 50]);
    let a = big.slice(&[Sl::r(3, 20), Sl::r(5, 30)]); // 17x25, lda = 50
    let b = big.slice(&[Sl::r(10, 35), Sl::r(0, 11)]); // 25x11, ldb = 50
    let want = naive_matmul(&a.to_vec(), &b.to_vec(), 17, 25, 11);
    close(&a.matmul(&b).to_vec(), &want);
    let at = big.slice(&[Sl::r(5, 30), Sl::r(3, 20)]).t(); // 17x25 transposed view
    let want_t = naive_matmul(&at.to_vec(), &b.to_vec(), 17, 25, 11);
    close(&at.matmul(&b).to_vec(), &want_t);
    let af = a.flip(1); // negative stride -> copied
    close(&af.matmul(&b).to_vec(), &naive_matmul(&af.to_vec(), &b.to_vec(), 17, 25, 11));
    let row = big.slice(&[Sl::r(7, 8), Sl::r(0, 25)]); // 1x25
    close(&row.matmul(&b).to_vec(), &naive_matmul(&row.to_vec(), &b.to_vec(), 1, 25, 11));
    let f = Array::<f32>::linspace(-1.0, 1.0, 30 * 20).reshape(&[30, 20]);
    let g = f.t().matmul(&f); // 20x20 via TRANS
    let fv: Vec<f64> = f.to_vec().iter().map(|&x| x as f64).collect();
    let ftv: Vec<f64> = f.t().to_vec().iter().map(|&x| x as f64).collect();
    let w = naive_matmul(&ftv, &fv, 20, 30, 20);
    for (x, y) in g.to_vec().iter().zip(&w) {
        assert!((*x as f64 - y).abs() < 1e-4);
    }
}

#[test]
fn transcendental_functions_match_rust() {
    // Runs through Accelerate vForce on macOS (or the shim with --features vforce-shim),
    // portable Rust elsewhere. Large size exercises the parallel chunk path.
    let n = 1_000_003;
    let x = Array::<f64>::linspace(0.001, 5.0, n);
    let xf = Array::<f32>::linspace(0.001, 5.0, n);
    let check = |got: Vec<f64>, f: fn(f64) -> f64, tol: f64| {
        for i in [0usize, 1, 32_767, 32_768, 500_000, n - 1] {
            let want = f(0.001 + (5.0 - 0.001) * i as f64 / (n - 1) as f64);
            assert!((got[i] - want).abs() <= tol * (1.0 + want.abs()), "i={i} got {} want {want}", got[i]);
        }
    };
    check(x.exp().to_vec(), f64::exp, 1e-12);
    check(x.ln().to_vec(), f64::ln, 1e-12);
    check(x.sqrt().to_vec(), f64::sqrt, 1e-12);
    check(x.tanh().to_vec(), f64::tanh, 1e-12);
    let up = |a: Array<f32>| a.to_vec().iter().map(|&v| v as f64).collect::<Vec<_>>();
    check(up(xf.exp()), f64::exp, 1e-5);
    check(up(xf.ln()), f64::ln, 1e-5);
    // non-contiguous input falls back to Rust and must still be right
    let m = x.slice(&[Sl::step(0, None, 3)]);
    assert!((m.exp().get(&[2]) - (m.get(&[2])).exp()).abs() < 1e-12);
    assert_eq!(Array::<f64>::zeros(&[0]).exp().size(), 0);
}
