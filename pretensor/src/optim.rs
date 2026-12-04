//! Optimizers, mirroring `torch.optim`.

use crate::tensor::Tensor;

pub trait Optimizer {
    fn step(&mut self);
    fn params(&self) -> &[Tensor];
    fn zero_grad(&self) {
        self.params().iter().for_each(|p| p.zero_grad());
    }
}

/// Stochastic gradient descent with optional momentum and weight decay.
pub struct Sgd {
    params: Vec<Tensor>,
    pub lr: f32,
    pub momentum: f32,
    pub weight_decay: f32,
    vel: Vec<Vec<f32>>,
}

impl Sgd {
    pub fn new(params: Vec<Tensor>, lr: f32, momentum: f32) -> Self {
        let vel = params.iter().map(|p| vec![0.0; p.numel()]).collect();
        Sgd { params, lr, momentum, weight_decay: 0.0, vel }
    }
}

impl Optimizer for Sgd {
    fn step(&mut self) {
        let (lr, mu, wd) = (self.lr, self.momentum, self.weight_decay);
        for (p, v) in self.params.iter().zip(self.vel.iter_mut()) {
            p.update(|w, g| {
                let Some(g) = g else { return };
                for i in 0..w.len() {
                    let gi = g[i] + wd * w[i];
                    v[i] = mu * v[i] + gi;
                    w[i] -= lr * v[i];
                }
            });
        }
    }
    fn params(&self) -> &[Tensor] {
        &self.params
    }
}

/// Adam (Kingma & Ba), with bias correction.
pub struct Adam {
    params: Vec<Tensor>,
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    t: i32,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl Adam {
    pub fn new(params: Vec<Tensor>, lr: f32) -> Self {
        let z = || params.iter().map(|p| vec![0.0; p.numel()]).collect::<Vec<_>>();
        let (m, v) = (z(), z());
        Adam { params, lr, beta1: 0.9, beta2: 0.999, eps: 1e-8, t: 0, m, v }
    }
}

impl Optimizer for Adam {
    fn step(&mut self) {
        self.t += 1;
        let (b1, b2, eps, lr) = (self.beta1, self.beta2, self.eps, self.lr);
        let c1 = 1.0 - b1.powi(self.t);
        let c2 = 1.0 - b2.powi(self.t);
        for ((p, m), v) in self.params.iter().zip(self.m.iter_mut()).zip(self.v.iter_mut()) {
            p.update(|w, g| {
                let Some(g) = g else { return };
                for i in 0..w.len() {
                    m[i] = b1 * m[i] + (1.0 - b1) * g[i];
                    v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i];
                    w[i] -= lr * (m[i] / c1) / ((v[i] / c2).sqrt() + eps);
                }
            });
        }
    }
    fn params(&self) -> &[Tensor] {
        &self.params
    }
}
