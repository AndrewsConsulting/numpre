//! Train a small CNN on images.
//!
//!   # synthetic shapes (no download)
//!   cargo run --release -p pretensor --example train -- --synthetic
//!   # MNIST / Fashion-MNIST: a folder with train-images-idx3-ubyte(.gz) etc.
//!   cargo run --release -p pretensor --example train -- --mnist data/mnist
//!   # your own images: root/<class>/*.png|jpg
//!   cargo run --release -p pretensor --example train -- --folder data/pets --size 64 --rgb
//!
//! Options: --epochs N (3)  --batch N (64)  --lr F (0.001)  --seed N (0)
use std::path::PathBuf;
use std::time::Instant;

use pretensor::data::{self, Dataset};
use pretensor::nn::{self, Module};
use pretensor::optim::{Adam, Optimizer};
use pretensor::{ops, Rng};

fn evaluate(model: &nn::Sequential, d: &Dataset, batch: usize) -> f32 {
    let _g = pretensor::no_grad();
    let mut ok = 0;
    for (x, y) in d.batches(batch, None) {
        ok += ops::argmax_rows(&model.forward(&x)).iter().zip(&y).filter(|(a, b)| a == b).count();
    }
    ok as f32 / d.len() as f32
}

fn find(dir: &PathBuf, stem: &str) -> PathBuf {
    for name in [stem.to_string(), format!("{stem}.gz")] {
        let p = dir.join(&name);
        if p.exists() {
            return p;
        }
    }
    eprintln!("missing {stem}(.gz) in {}", dir.display());
    std::process::exit(1);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).map(|i| args[i + 1].clone());
    let has = |k: &str| args.iter().any(|a| a == k);
    let epochs: usize = get("--epochs").map(|v| v.parse().unwrap()).unwrap_or(3);
    let batch: usize = get("--batch").map(|v| v.parse().unwrap()).unwrap_or(64);
    let lr: f32 = get("--lr").map(|v| v.parse().unwrap()).unwrap_or(1e-3);
    let mut rng = Rng::new(get("--seed").map(|v| v.parse().unwrap()).unwrap_or(0));

    let (mut train, mut test) = if let Some(dir) = get("--mnist") {
        let dir = PathBuf::from(dir);
        let tr = data::load_idx(&find(&dir, "train-images-idx3-ubyte"), &find(&dir, "train-labels-idx1-ubyte")).unwrap();
        let te = data::load_idx(&find(&dir, "t10k-images-idx3-ubyte"), &find(&dir, "t10k-labels-idx1-ubyte")).unwrap();
        (tr, te)
    } else if let Some(dir) = get("--folder") {
        #[cfg(feature = "image")]
        {
            let size: usize = get("--size").map(|v| v.parse().unwrap()).unwrap_or(32);
            let d = data::load_image_folder(&PathBuf::from(dir), size, size, !has("--rgb")).unwrap();
            d.split(0.2, &mut rng)
        }
        #[cfg(not(feature = "image"))]
        {
            let _ = dir;
            panic!("built without the `image` feature")
        }
    } else {
        if !has("--synthetic") {
            eprintln!("no data given: using --synthetic shapes (see the file header for MNIST / image folders)");
        }
        data::synthetic_shapes(6000, 28, &mut rng).split(0.2, &mut rng)
    };
    assert_eq!(train.height, train.width, "square images expected (use --size)");
    assert!(train.height % 4 == 0, "image side must be divisible by 4");
    let (mean, std) = {
        let n = train.images.len() as f32;
        let m = train.images.iter().sum::<f32>() / n;
        let v = train.images.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / n;
        (m, v.sqrt().max(1e-6))
    };
    train.normalize(mean, std);
    test.normalize(mean, std);

    let classes = train.classes.len();
    let model = nn::small_cnn(train.channels, classes, train.height, &mut rng);
    let n_params: usize = model.parameters().iter().map(|p| p.numel()).sum();
    println!(
        "train {} / test {} images, {}x{}x{}, {} classes | model {} params | Accelerate: {} | {} threads",
        train.len(), test.len(), train.channels, train.height, train.width, classes, n_params,
        numpre::blas_enabled(), rayon::current_num_threads()
    );
    let mut opt = Adam::new(model.parameters(), lr);
    for epoch in 1..=epochs {
        let t = Instant::now();
        let (mut loss_sum, mut nb) = (0f32, 0);
        for (x, y) in train.batches(batch, Some(&mut rng)) {
            let loss = ops::cross_entropy(&model.forward(&x), &y);
            opt.zero_grad();
            loss.backward();
            opt.step();
            loss_sum += loss.item();
            nb += 1;
        }
        let secs = t.elapsed().as_secs_f64();
        println!(
            "epoch {epoch}: loss {:.4} | test accuracy {:.2}% | {:.0} images/s",
            loss_sum / nb as f32,
            100.0 * evaluate(&model, &test, 256),
            train.len() as f64 / secs
        );
    }
}
