//! Layers (`Module`s) and model containers, mirroring `torch.nn`.

use crate::ops;
use crate::tensor::{Rng, Tensor};

pub trait Module {
    fn forward(&self, x: &Tensor) -> Tensor;
    /// Trainable tensors, in a stable order.
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}

fn uniform(n: usize, bound: f32, rng: &mut Rng) -> Vec<f32> {
    (0..n).map(|_| rng.range(-bound, bound)).collect()
}

/// y = x · W + b, with W stored as [in, out].
pub struct Linear {
    pub weight: Tensor,
    pub bias: Tensor,
}

impl Linear {
    /// He (Kaiming) uniform init for ReLU networks.
    pub fn new(inp: usize, out: usize, rng: &mut Rng) -> Self {
        let wb = (6.0 / inp as f32).sqrt();
        let bb = 1.0 / (inp as f32).sqrt();
        Linear { weight: Tensor::param(uniform(inp * out, wb, rng), &[inp, out]), bias: Tensor::param(uniform(out, bb, rng), &[out]) }
    }
}

impl Module for Linear {
    fn forward(&self, x: &Tensor) -> Tensor {
        ops::add_bias(&ops::matmul(x, &self.weight), &self.bias)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone(), self.bias.clone()]
    }
}

/// 2-D convolution layer, weight [out, in, k, k].
pub struct Conv2d {
    pub weight: Tensor,
    pub bias: Tensor,
    pub stride: usize,
    pub padding: usize,
}

impl Conv2d {
    pub fn new(cin: usize, cout: usize, k: usize, stride: usize, padding: usize, rng: &mut Rng) -> Self {
        let fan_in = cin * k * k;
        let wb = (6.0 / fan_in as f32).sqrt();
        let bb = 1.0 / (fan_in as f32).sqrt();
        Conv2d {
            weight: Tensor::param(uniform(cout * fan_in, wb, rng), &[cout, cin, k, k]),
            bias: Tensor::param(uniform(cout, bb, rng), &[cout]),
            stride,
            padding,
        }
    }
}

impl Module for Conv2d {
    fn forward(&self, x: &Tensor) -> Tensor {
        ops::conv2d(x, &self.weight, Some(&self.bias), self.stride, self.padding)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone(), self.bias.clone()]
    }
}

pub struct ReLU;
impl Module for ReLU {
    fn forward(&self, x: &Tensor) -> Tensor {
        ops::relu(x)
    }
}

pub struct MaxPool2d {
    pub kernel: usize,
    pub stride: usize,
}
impl MaxPool2d {
    pub fn new(kernel: usize) -> Self {
        MaxPool2d { kernel, stride: kernel }
    }
}
impl Module for MaxPool2d {
    fn forward(&self, x: &Tensor) -> Tensor {
        ops::max_pool2d(x, self.kernel, self.stride)
    }
}

pub struct Flatten;
impl Module for Flatten {
    fn forward(&self, x: &Tensor) -> Tensor {
        ops::flatten(x)
    }
}

/// Runs layers in order, like `torch.nn.Sequential`.
pub struct Sequential(pub Vec<Box<dyn Module>>);

impl Sequential {
    pub fn new() -> Self {
        Sequential(Vec::new())
    }
    pub fn add(mut self, m: impl Module + 'static) -> Self {
        self.0.push(Box::new(m));
        self
    }
}

impl Default for Sequential {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Sequential {
    fn forward(&self, x: &Tensor) -> Tensor {
        let mut h = x.clone();
        for m in &self.0 {
            h = m.forward(&h);
        }
        h
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.0.iter().flat_map(|m| m.parameters()).collect()
    }
}

/// A small CNN for 1×28×28 images (MNIST-sized): two conv blocks then a linear head.
pub fn small_cnn(in_ch: usize, classes: usize, side: usize, rng: &mut Rng) -> Sequential {
    let s = side / 4;
    Sequential::new()
        .add(Conv2d::new(in_ch, 16, 3, 1, 1, rng))
        .add(ReLU)
        .add(MaxPool2d::new(2))
        .add(Conv2d::new(16, 32, 3, 1, 1, rng))
        .add(ReLU)
        .add(MaxPool2d::new(2))
        .add(Flatten)
        .add(Linear::new(32 * s * s, classes, rng))
}

/// A wider CNN with a hidden layer: conv32 → pool → conv64 → pool → fc128 → fc(classes).
/// Side must be divisible by 4.
pub fn medium_cnn(in_ch: usize, classes: usize, side: usize, rng: &mut Rng) -> Sequential {
    let s = side / 4;
    Sequential::new()
        .add(Conv2d::new(in_ch, 32, 3, 1, 1, rng))
        .add(ReLU)
        .add(MaxPool2d::new(2))
        .add(Conv2d::new(32, 64, 3, 1, 1, rng))
        .add(ReLU)
        .add(MaxPool2d::new(2))
        .add(Flatten)
        .add(Linear::new(64 * s * s, 128, rng))
        .add(ReLU)
        .add(Linear::new(128, classes, rng))
}
