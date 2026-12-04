# pretensor

A small PyTorch-style deep-learning library in Rust for image models:
tensors with automatic differentiation, convolution and linear layers,
SGD and Adam, and image loaders. Every matrix multiply goes through
[numpre](https://crates.io/crates/numpre), so on a Mac it runs on Apple Accelerate.

```rust
use pretensor::{data, nn::{self, Module}, ops, optim::{Adam, Optimizer}, Rng};

let mut rng = Rng::new(0);
let (train, test) = data::synthetic_shapes(6000, 28, &mut rng).split(0.2, &mut rng);
let model = nn::small_cnn(1, 3, 28, &mut rng);          // conv-relu-pool ×2 + linear
let mut opt = Adam::new(model.parameters(), 1e-3);
for (x, y) in train.batches(64, Some(&mut rng)) {
    let loss = ops::cross_entropy(&model.forward(&x), &y);
    opt.zero_grad();
    loss.backward();
    opt.step();
}
```

## What's included (v0.1)
| Area | Contents |
|---|---|
| Tensor | f32, NCHW layout, reverse-mode autograd, `backward()`, `no_grad()` |
| Ops | `matmul`, `add`, `scale`, `add_bias`, `relu`, `conv2d` (stride, padding), `max_pool2d`, `flatten`/`reshape`, `cross_entropy` |
| Layers | `Linear`, `Conv2d`, `ReLU`, `MaxPool2d`, `Flatten`, `Sequential`, `small_cnn` |
| Optimizers | `Sgd` (momentum, weight decay), `Adam` |
| Data | MNIST/Fashion-MNIST IDX files (plain or `.gz`), image folders (`root/<class>/*.png\|jpg`, RGB or grayscale, resized), synthetic shapes |
| Speed | convolution as im2col + one large GEMM per layer; Accelerate on macOS; rayon across cores |

## Verified against PyTorch
`tests/torch_compare.py` gives the same CNN identical weights and the same
batch in both libraries:

| Output | Max relative error |
|---|---|
| logits | 1.3e-6 |
| loss | 1.0e-7 |
| all six parameter gradients | ≤ 1.9e-6 |

`tests/grad.rs` also checks every op against finite differences.

## Speed (batch 64, 1×28×28, small CNN; ms per step, lower is better)
Measured on a 2-core Linux cloud VM **without Accelerate**, against PyTorch 2.15 on CPU:

| | PyTorch | pretensor | |
|---|---:|---:|---:|
| train step (forward + backward + SGD) | 6.81 | 19.52 | 0.35× |
| inference | 3.71 | 8.09 | 0.46× |

PyTorch's CPU convolutions use oneDNN, which is heavily tuned. On a Mac,
pretensor's matrix multiplies use Accelerate, so the gap should narrow; run
`python3 pretensor/tests/torch_compare.py` there to measure it.

## Train
```bash
cargo run --release -p pretensor --example train -- --synthetic
cargo run --release -p pretensor --example train -- --mnist data/mnist          # IDX files
cargo run --release -p pretensor --example train -- --folder data/pets --size 64 --rgb
```

## Not yet (roadmap)
- Batch norm, dropout, residual blocks; more losses and activations.
- Metal GPU backend: unified memory means arrays need no copy to reach the GPU.
- A fused conv + ReLU + pool kernel and Winograd 3×3 convolution.
- Saving and loading weights (safetensors), and Python bindings. `pretensor` is taken on PyPI by an unrelated project, so they need another name.
