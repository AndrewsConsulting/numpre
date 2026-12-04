//! # pretensor — a small PyTorch-style deep-learning library in Rust
//!
//! Tensors with reverse-mode autograd, convolution and linear layers, SGD and
//! Adam, and image loaders, aimed at training image models on a laptop. Every
//! matrix multiply runs through [`numpre`], so on macOS it uses Apple Accelerate.
//!
//! ```
//! use pretensor::{nn::{self, Module}, ops, optim::{Adam, Optimizer}, Rng};
//! let mut rng = Rng::new(0);
//! let data = pretensor::data::synthetic_shapes(64, 16, &mut rng);
//! let model = nn::small_cnn(1, 3, 16, &mut rng);
//! let mut opt = Adam::new(model.parameters(), 1e-3);
//! for (x, y) in data.batches(32, Some(&mut rng)) {
//!     let loss = ops::cross_entropy(&model.forward(&x), &y);
//!     opt.zero_grad();
//!     loss.backward();
//!     opt.step();
//! }
//! ```

mod blas;
pub mod data;
pub mod metrics;
pub mod nn;
pub mod ops;
pub mod optim;
mod tensor;

pub use tensor::{no_grad, NoGradGuard, Rng, Tensor};
