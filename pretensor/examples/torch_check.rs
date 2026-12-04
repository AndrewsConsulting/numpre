//! Used by tests/torch_compare.py: load weights + a batch written by PyTorch,
//! run forward/backward, dump logits, loss and gradients; then time training steps.
//!
//!   cargo run --release -p pretensor --example torch_check -- <dir>
use std::time::Instant;

use pretensor::{nn::{self, Module}, ops, optim::{Optimizer, Sgd}, Rng, Tensor};

fn read_f32(path: &str) -> Vec<f32> {
    std::fs::read(path).expect(path).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn write_f32(path: &str, v: &[f32]) {
    std::fs::write(path, v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
}

fn main() {
    let dir = std::env::args().nth(1).expect("usage: torch_check <dir>");
    let cfg: Vec<usize> = std::fs::read_to_string(format!("{dir}/cfg.txt")).unwrap().split_whitespace().map(|s| s.parse().unwrap()).collect();
    let (n, side, classes, steps) = (cfg[0], cfg[1], cfg[2], cfg[3]);
    let mut rng = Rng::new(0);
    let model = nn::small_cnn(1, classes, side, &mut rng);
    // overwrite parameters with PyTorch's (same order: conv1 w,b, conv2 w,b, linear w,b)
    for (i, p) in model.parameters().iter().enumerate() {
        let v = read_f32(&format!("{dir}/p{i}.bin"));
        assert_eq!(v.len(), p.numel(), "param {i} size");
        p.update(|w, _| w.copy_from_slice(&v));
    }
    let x = Tensor::new(read_f32(&format!("{dir}/x.bin")), &[n, 1, side, side]);
    let y: Vec<usize> = read_f32(&format!("{dir}/y.bin")).iter().map(|v| *v as usize).collect();

    let logits = model.forward(&x);
    let loss = ops::cross_entropy(&logits, &y);
    loss.backward();
    write_f32(&format!("{dir}/rs_logits.bin"), &logits.to_vec());
    write_f32(&format!("{dir}/rs_loss.bin"), &[loss.item()]);
    for (i, p) in model.parameters().iter().enumerate() {
        write_f32(&format!("{dir}/rs_g{i}.bin"), &p.grad().unwrap());
    }

    // Timing: full training steps (forward + backward + SGD) on this batch.
    let mut opt = Sgd::new(model.parameters(), 0.01, 0.9);
    let mut step = || {
        let loss = ops::cross_entropy(&model.forward(&x), &y);
        opt.zero_grad();
        loss.backward();
        opt.step();
    };
    for _ in 0..3 {
        step();
    }
    let t = Instant::now();
    for _ in 0..steps {
        step();
    }
    let train_ms = t.elapsed().as_secs_f64() * 1e3 / steps as f64;
    let t = Instant::now();
    {
        let _g = pretensor::no_grad();
        for _ in 0..steps {
            std::hint::black_box(model.forward(&x));
        }
    }
    let infer_ms = t.elapsed().as_secs_f64() * 1e3 / steps as f64;
    println!("{{\"train_step_ms\":{train_ms:.3},\"inference_ms\":{infer_ms:.3},\"threads\":{},\"accelerate\":{}}}", rayon::current_num_threads(), numpre::blas_enabled());
}
