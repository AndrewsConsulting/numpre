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
| Ops | `matmul`, `add`, `scale`, `add_bias`, `relu`, `conv2d` (stride, padding), `max_pool2d`, `flatten`/`reshape`, `cross_entropy`, `cross_entropy_weighted`, `mil_topk` |
| Layers | `Linear`, `Conv2d`, `ReLU`, `MaxPool2d`, `Flatten`, `Sequential`, `small_cnn`, `medium_cnn` |
| Metrics | ROC AUC (binary / macro one-vs-rest), accuracy, sensitivity, specificity, confusion matrix, validation-chosen threshold |
| Optimizers | `Sgd` (momentum, weight decay), `Adam` |
| Data | MedMNIST download + `.npz` loader (any NumPy `.npz`/`.npy`), MNIST/Fashion-MNIST IDX files (plain or `.gz`), image folders (`root/<class>/*.png\|jpg`, RGB or grayscale, resized), synthetic shapes |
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

## Speed (small CNN, 1×28×28 images; ms per step, lower is better)
**MacBook Air M4**, pretensor with Apple Accelerate vs PyTorch 2.15.0 **on the CPU**, both on 4 threads:

| | PyTorch | pretensor | |
|---|---:|---:|---:|
| train step, batch 64 (forward + backward + SGD) | 11.34 | 9.04 | **1.25×** |
| inference, batch 64 | 2.84 | 3.34 | 0.85× |

- These are single runs on a fanless laptop. At batch 128 the training lead was 1.12×, and inference was 0.71×.
- PyTorch's MPS GPU backend was not compared.
- Full table: [BENCHMARKS.md](../BENCHMARKS.md).

On a 2-core Linux VM without Accelerate, pretensor was slower: 0.35× for training and 0.46× for inference against PyTorch's oneDNN kernels.

## Medical imaging benchmark (MedMNIST)
[MedMNIST v2](https://medmnist.com/) is a public collection of standardised biomedical image datasets (CC BY 4.0) with official train / validation / test splits. Examples:
- PneumoniaMNIST: chest X-ray, 2 classes;
- BreastMNIST: breast ultrasound, 2 classes;
- DermaMNIST and BloodMNIST: RGB, multi-class.

pretensor reads its `.npz` files directly (`data::load_medmnist`). It reports the metrics used in medical imaging (`metrics::report`):
- ROC AUC;
- accuracy;
- per-class sensitivity and specificity;
- confusion matrix.

Everything on the pretensor side is Rust:
- **Download:** `data::download_medmnist` fetches the file from MedMNIST's official Zenodo record over HTTPS into `~/.medmnist`, then checks it before use.
- **Then:** loading, training and evaluation.

```bash
# pretensor only: no Python needed
cargo run --release -p pretensor --example medmnist -- pneumoniamnist --epochs 10
cargo run --release -p pretensor --example medmnist -- breastmnist --epochs 10

# pretensor vs PyTorch: same CNN, settings and thread count
# (Python is used only to run PyTorch); writes benchmarks/medmnist-<date>/results.csv
pip3 install torch numpy
python3 pretensor/tests/medmnist_benchmark.py pneumoniamnist breastmnist --epochs 10 --threads 4
```
Supported datasets: pathmnist, dermamnist, octmnist, pneumoniamnist, retinamnist, breastmnist, bloodmnist, tissuemnist, organamnist, organcmnist, organsmnist.
Use `MEDMNIST_ROOT` to change the download folder, or `PRETENSOR_MEDMNIST_URL` to use a mirror.
Both libraries keep the epoch with the best validation AUC and evaluate it once on the test split.
Multi-label ChestMNIST and the 3D datasets are not supported yet.
**For research and education only. Not a diagnostic tool.**

## MAPLE-style two-stage pipeline for breast images
`examples/maple_breast.rs` adapts the MAPLE idea (a small model picks the regions that matter, then a second model decides only from those) to breast imaging, in pure Rust:

1. **Stage 1, region selection:** a small CNN scores every 32×32 tile of the image.
   - It learns from image-level labels only, through multiple-instance learning: an image's prediction is the mean of its top-k tiles. No lesion outlines are needed.
2. **Stage 2, decision:** a second CNN sees only the top 3 spread-out tiles plus a low-resolution overview of the whole image.
   - It outputs the probability of the positive class (class 0 = malignant in BreastMNIST) and a structured text report that lists the regions.
3. **Tuning for the rare class:**
   - class-weighted loss and left-right flips during training;
   - the best epoch is chosen by validation AUC;
   - the decision threshold is chosen on the validation set (Youden's J, or a minimum sensitivity with `--min-sens`).

```bash
# Rust only (downloads BreastMNIST at 128x128 from Zenodo)
cargo run --release -p pretensor --example maple_breast -- breastmnist_128

# the same method in PyTorch, then a comparison of accuracy, speed and memory
python3 pretensor/tests/maple_compare.py breastmnist_128 --threads 4 --seeds 0 1 2
```
MAPLE's second stage is a large language model writing reports. Here it is a small classifier plus a template report, so both libraries can be compared like for like. **For research and education only. Not a diagnostic tool.**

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
