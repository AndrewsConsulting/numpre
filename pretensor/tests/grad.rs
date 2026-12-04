//! Finite-difference gradient checks for every differentiable op.
use pretensor::{nn::{self, Module}, ops, optim::{Adam, Optimizer, Sgd}, Rng, Tensor};

fn rand(n: usize, rng: &mut Rng) -> Vec<f32> {
    (0..n).map(|_| rng.range(-1.0, 1.0)).collect()
}

/// Scalar = sum(out ⊙ R) for a fixed random R, built only from differentiable ops.
fn weighted_sum(out: &Tensor, r: &Tensor) -> Tensor {
    let n = out.shape()[0];
    let flat = ops::flatten(out);
    let per_row = ops::matmul(&flat, r); // [N,1]
    let ones = Tensor::new(vec![1.0; n], &[1, n]);
    ops::matmul(&ones, &per_row).reshape(&[1])
}

/// Compare autograd against central differences for every element of `x`.
fn check(name: &str, x_data: Vec<f32>, shape: &[usize], f: &dyn Fn(&Tensor) -> Tensor, tol: f32) {
    let mut rng = Rng::new(99);
    let x = Tensor::param(x_data.clone(), shape);
    let probe = f(&x);
    let rest = probe.numel() / probe.shape()[0];
    let r = Tensor::new(rand(rest, &mut rng), &[rest, 1]);
    let loss = weighted_sum(&probe, &r);
    loss.backward();
    let g = x.grad().expect("no gradient");
    let eps = 1e-2f32;
    let mut worst = 0f32;
    for i in 0..x_data.len() {
        let eval = |d: f32| {
            let mut v = x_data.clone();
            v[i] += d;
            weighted_sum(&f(&Tensor::new(v, shape)), &r).item()
        };
        let num = (eval(eps) - eval(-eps)) / (2.0 * eps);
        let err = (num - g[i]).abs() / (1.0 + num.abs());
        worst = worst.max(err);
    }
    assert!(worst < tol, "{name}: worst relative gradient error {worst}");
}

#[test]
fn grad_matmul_bias_relu() {
    let mut rng = Rng::new(1);
    let w = Tensor::new(rand(5 * 4, &mut rng), &[5, 4]);
    let b = Tensor::new(rand(4, &mut rng), &[4]);
    check("matmul+bias+relu", rand(3 * 5, &mut rng), &[3, 5], &|x| ops::relu(&ops::add_bias(&ops::matmul(x, &w), &b)), 2e-2);
}

#[test]
fn grad_conv2d_input_and_weight() {
    let mut rng = Rng::new(2);
    let w = Tensor::new(rand(4 * 3 * 3 * 3, &mut rng), &[4, 3, 3, 3]);
    let b = Tensor::new(rand(4, &mut rng), &[4]);
    for &(stride, pad) in &[(1, 1), (2, 0), (2, 1)] {
        check("conv2d dx", rand(2 * 3 * 6 * 7, &mut rng), &[2, 3, 6, 7], &|x| ops::conv2d(x, &w, Some(&b), stride, pad), 2e-2);
    }
    let x = Tensor::new(rand(2 * 3 * 5 * 5, &mut rng), &[2, 3, 5, 5]);
    check("conv2d dw", rand(4 * 3 * 3 * 3, &mut rng), &[4, 3, 3, 3], &|w| ops::conv2d(&x, w, None, 1, 1), 2e-2);
}

#[test]
fn grad_maxpool_and_flatten() {
    let mut rng = Rng::new(3);
    // distinct values avoid ties, where max is not differentiable
    let mut v: Vec<f32> = (0..2 * 2 * 6 * 6).map(|i| i as f32 * 0.37).collect();
    rng.shuffle(&mut v);
    check("max_pool2d", v, &[2, 2, 6, 6], &|x| ops::max_pool2d(x, 2, 2), 2e-2);
}

#[test]
fn grad_cross_entropy() {
    let mut rng = Rng::new(4);
    let x = Tensor::param(rand(4 * 5, &mut rng), &[4, 5]);
    let t = [0usize, 3, 4, 1];
    let loss = ops::cross_entropy(&x, &t);
    loss.backward();
    let g = x.grad().unwrap();
    let base = x.to_vec();
    for i in 0..base.len() {
        let e = |d: f32| {
            let mut v = base.clone();
            v[i] += d;
            ops::cross_entropy(&Tensor::new(v, &[4, 5]), &t).item()
        };
        let num = (e(1e-2) - e(-1e-2)) / 2e-2;
        assert!((num - g[i]).abs() < 1e-3, "ce grad {i}: {num} vs {}", g[i]);
    }
}

#[test]
fn no_grad_records_nothing_and_shared_param_accumulates() {
    let p = Tensor::param(vec![1.0, 2.0], &[1, 2]);
    {
        let _g = pretensor::no_grad();
        assert!(!ops::relu(&p).requires_grad());
    }
    // p used twice: gradients must add up
    let s = ops::add(&p, &p);
    let w = Tensor::new(vec![1.0, 1.0], &[2, 1]);
    ops::matmul(&s, &w).reshape(&[1]).backward();
    assert_eq!(p.grad().unwrap(), vec![2.0, 2.0]);
}

#[test]
fn cnn_learns_synthetic_shapes() {
    let mut rng = Rng::new(7);
    let data = pretensor::data::synthetic_shapes(1200, 16, &mut rng);
    let (train, test) = data.split(0.2, &mut rng);
    let model = nn::small_cnn(1, 3, 16, &mut rng);
    let mut opt = Adam::new(model.parameters(), 3e-3);
    for _ in 0..8 {
        for (x, y) in train.batches(32, Some(&mut rng)) {
            let loss = ops::cross_entropy(&model.forward(&x), &y);
            opt.zero_grad();
            loss.backward();
            opt.step();
        }
    }
    let _g = pretensor::no_grad();
    let (mut ok, mut n) = (0, 0);
    for (x, y) in test.batches(64, None) {
        let p = ops::argmax_rows(&model.forward(&x));
        ok += p.iter().zip(&y).filter(|(a, b)| a == b).count();
        n += y.len();
    }
    let acc = ok as f32 / n as f32;
    assert!(acc > 0.9, "test accuracy {acc}");
    // SGD also reduces the loss
    let mut sgd = Sgd::new(model.parameters(), 0.01, 0.9);
    let (x, y) = &train.batches(64, None)[0];
    drop(_g);
    let l0 = ops::cross_entropy(&model.forward(x), y);
    sgd.zero_grad();
    l0.backward();
    sgd.step();
    let l1 = ops::cross_entropy(&model.forward(x), y).item();
    assert!(l1 <= l0.item() + 1e-4);
}

#[test]
fn grad_weighted_cross_entropy_and_mil_topk() {
    let mut rng = Rng::new(5);
    // weighted CE vs finite differences
    let base: Vec<f32> = (0..6 * 2).map(|_| rng.range(-1.0, 1.0)).collect();
    let t = [0usize, 1, 1, 0, 1, 1];
    let w = [3.0f32, 1.0];
    let x = Tensor::param(base.clone(), &[6, 2]);
    ops::cross_entropy_weighted(&x, &t, &w).backward();
    let g = x.grad().unwrap();
    for i in 0..base.len() {
        let e = |d: f32| {
            let mut v = base.clone();
            v[i] += d;
            ops::cross_entropy_weighted(&Tensor::new(v, &[6, 2]), &t, &w).item()
        };
        let num = (e(1e-2) - e(-1e-2)) / 2e-2;
        assert!((num - g[i]).abs() < 1e-3, "wce grad {i}: {num} vs {}", g[i]);
    }
    // equal weights == plain CE
    let a = ops::cross_entropy_weighted(&Tensor::new(base.clone(), &[6, 2]), &t, &[1.0, 1.0]).item();
    let b = ops::cross_entropy(&Tensor::new(base.clone(), &[6, 2]), &t).item();
    assert!((a - b).abs() < 1e-6);

    // MIL top-k: distinct scores so the selection is stable under small perturbations
    let tiles = 5;
    let mut v: Vec<f32> = (0..2 * tiles * 2).map(|i| (i as f32 * 0.731).sin() * 2.0).collect();
    rng.shuffle(&mut v);
    check("mil_topk", v, &[2 * tiles, 2], &|x| ops::mil_topk(x, tiles, 2, 0).0, 2e-2);
}
