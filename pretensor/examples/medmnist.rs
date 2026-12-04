//! Train and evaluate a CNN on a MedMNIST 2D dataset (e.g. PneumoniaMNIST,
//! BreastMNIST, DermaMNIST, BloodMNIST) with pretensor.
//!
//!   cargo run --release -p pretensor --example medmnist -- pneumoniamnist
//!
//! The dataset is downloaded in Rust from MedMNIST's official Zenodo record
//! into ~/.medmnist on first use. A path to an existing .npz also works.
//!
//! Options: --model small|medium (medium)  --epochs N (10)  --batch N (128)
//!          --lr F (0.001)  --seed N (0)  --json out.json  --download-only
//!
//! Uses the official train / val / test split. The epoch with the best
//! validation AUC is kept and evaluated once on the test split.
//! For research and education only; not a diagnostic tool.
use std::path::PathBuf;
use std::time::Instant;

use pretensor::data::{self, Dataset};
use pretensor::metrics::{self, Report};
use pretensor::nn::{self, Module, Sequential};
use pretensor::optim::{Adam, Optimizer};
use pretensor::{ops, Rng};

fn evaluate(model: &Sequential, d: &Dataset, classes: usize) -> Report {
    let _g = pretensor::no_grad();
    let mut probs = Vec::with_capacity(d.len() * classes);
    for (x, _) in d.batches(256, None) {
        probs.extend(metrics::softmax(&model.forward(&x)));
    }
    metrics::report(&probs, &d.labels, classes)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).map(|i| args[i + 1].clone());
    let target = args.get(1).filter(|a| !a.starts_with("--")).expect("usage: medmnist <dataset name | file.npz> [options]").clone();
    let path = if target.ends_with(".npz") && PathBuf::from(&target).exists() {
        PathBuf::from(&target)
    } else {
        match data::download_medmnist(&target) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
    };
    if args.iter().any(|a| a == "--download-only") {
        println!("{}", path.display());
        return;
    }
    let epochs: usize = get("--epochs").map(|v| v.parse().unwrap()).unwrap_or(10);
    let batch: usize = get("--batch").map(|v| v.parse().unwrap()).unwrap_or(128);
    let lr: f32 = get("--lr").map(|v| v.parse().unwrap()).unwrap_or(1e-3);
    let seed: u64 = get("--seed").map(|v| v.parse().unwrap()).unwrap_or(0);
    let model_name = get("--model").unwrap_or_else(|| "medium".into());

    let t_load = Instant::now();
    let mut train = data::load_medmnist(&path, "train").unwrap();
    let mut val = data::load_medmnist(&path, "val").unwrap();
    let mut test = data::load_medmnist(&path, "test").unwrap();
    let load_s = t_load.elapsed().as_secs_f64();
    for d in [&mut train, &mut val, &mut test] {
        d.normalize(0.5, 0.5); // same as the MedMNIST reference code
    }
    let classes = [&train, &val, &test].iter().flat_map(|d| d.labels.iter()).max().unwrap() + 1;
    let mut rng = Rng::new(seed);
    let side = train.height;
    assert!(side % 4 == 0, "image side must be divisible by 4");
    let model = match model_name.as_str() {
        "small" => nn::small_cnn(train.channels, classes, side, &mut rng),
        _ => nn::medium_cnn(train.channels, classes, side, &mut rng),
    };
    let params = model.parameters();
    let n_params: usize = params.iter().map(|p| p.numel()).sum();
    let mut counts = vec![0usize; classes];
    train.labels.iter().for_each(|&l| counts[l] += 1);
    let name = path.file_stem().unwrap().to_string_lossy().to_string();
    println!(
        "{name}: train {} / val {} / test {} images, {}x{}x{}, {} classes (train counts {:?}) | {model_name} CNN, {n_params} params | Accelerate: {} | {} threads",
        train.len(), val.len(), test.len(), train.channels, side, train.width, classes, counts,
        numpre::blas_enabled(), rayon::current_num_threads()
    );

    let mut opt = Adam::new(params.clone(), lr);
    let mut best: (f64, f64, usize, Vec<Vec<f32>>) = (f64::NEG_INFINITY, 0.0, 0, Vec::new());
    let t_train = Instant::now();
    let mut train_compute = 0f64;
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
        train_compute += secs;
        let v = evaluate(&model, &val, classes);
        let improved = v.auc > best.0 || (v.auc == best.0 && v.accuracy > best.1);
        if improved {
            best = (v.auc, v.accuracy, epoch, params.iter().map(|p| p.to_vec()).collect());
        }
        println!(
            "epoch {epoch:>2}: loss {:.4} | val AUC {:.3} ACC {:.3}{} | {:.0} images/s",
            loss_sum / nb as f32, v.auc, v.accuracy, if improved { " *" } else { "" }, train.len() as f64 / secs
        );
    }
    let total_s = t_train.elapsed().as_secs_f64();
    for (p, w) in params.iter().zip(&best.3) {
        p.update(|d, _| d.copy_from_slice(w));
    }
    let t = Instant::now();
    let r = evaluate(&model, &test, classes);
    let test_s = t.elapsed().as_secs_f64();

    println!("\nTest set (best epoch {} by validation AUC):", best.2);
    println!("  AUC {:.3} | ACC {:.3} | n = {}", r.auc, r.accuracy, r.n);
    for k in 0..classes {
        println!("  class {k}: sensitivity {:.3}  specificity {:.3}", r.sensitivity[k], r.specificity[k]);
    }
    println!("  confusion (rows = true, cols = predicted): {:?}", r.confusion);
    println!(
        "  training {:.1} s total ({:.0} images/s while training) | test inference {:.1} ms for {} images",
        total_s, (train.len() * epochs) as f64 / train_compute, test_s * 1e3, test.len()
    );

    let fmt = |v: &[f64]| v.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(",");
    let json = format!(
        "{{\"lib\":\"pretensor\",\"dataset\":\"{name}\",\"model\":\"{model_name}\",\"params\":{n_params},\"epochs\":{epochs},\"batch\":{batch},\"lr\":{lr},\"seed\":{seed},\
\"threads\":{},\"accelerate\":{},\"best_epoch\":{},\"val_auc\":{:.4},\"test_auc\":{:.4},\"test_acc\":{:.4},\"sensitivity\":[{}],\"specificity\":[{}],\
\"confusion\":{:?},\"train_seconds\":{:.3},\"train_images_per_s\":{:.1},\"test_inference_ms\":{:.3},\"load_seconds\":{:.3},\"n_test\":{}}}",
        rayon::current_num_threads(), numpre::blas_enabled(), best.2, best.0, r.auc, r.accuracy, fmt(&r.sensitivity), fmt(&r.specificity),
        r.confusion, total_s, (train.len() * epochs) as f64 / train_compute, test_s * 1e3, load_s, r.n
    );
    println!("{json}");
    if let Some(out) = get("--json") {
        std::fs::write(out, json + "\n").unwrap();
    }
}
