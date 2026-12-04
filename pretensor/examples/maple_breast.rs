//! MAPLE-style two-stage pipeline for breast images, in pure Rust.
//!
//!   cargo run --release -p pretensor --example maple_breast -- breastmnist_128
//!
//! MAPLE (pathology) idea, adapted to breast imaging:
//!   Stage 1 - region selection: a small CNN scores every tile of the image.
//!             It is trained with image labels only (multiple-instance learning:
//!             the image's prediction is the mean of its top-k tiles), so no
//!             lesion outlines are needed. The highest-scoring tiles, spread
//!             apart, are the "regions that matter".
//!   Stage 2 - decision: a second CNN looks only at the top-3 regions plus a
//!             low-resolution overview of the whole image, outputs the
//!             probability of the positive class (default 0 = malignant in
//!             BreastMNIST) and a structured text report.
//! Fine-tuning for the rare class: class-weighted loss, left-right flip
//! augmentation, model selection on validation AUC, and the decision threshold
//! chosen on the validation set (Youden J, optional minimum sensitivity).
//!
//! Options: --tile 32 --stride 16 --k 4 --epochs1 20 --epochs2 20 --batch 32
//!          --lr 0.001 --seed 0 --positive 0 --min-sens 0.0 --reports 10
//!          --json out.json --out-dir DIR
//! For research and education only; not a diagnostic tool.
use std::path::PathBuf;
use std::time::Instant;

use pretensor::data::{self, Dataset};
use pretensor::metrics;
use pretensor::nn::{self, Module, Sequential};
use pretensor::optim::{Adam, Optimizer};
use pretensor::{ops, Rng, Tensor};

fn peak_rss_mb() -> f64 {
    #[cfg(unix)]
    {
        let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
        unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
        let v = ru.ru_maxrss as f64;
        if cfg!(target_os = "macos") { v / 1e6 } else { v / 1e3 }
    }
    #[cfg(not(unix))]
    {
        f64::NAN
    }
}

struct Cfg {
    tile: usize,
    stride: usize,
    k: usize,
    pos: usize,
}

/// Images `idx` of `d` as one contiguous buffer, optionally flipped.
fn gather(d: &Dataset, idx: &[usize], flip: Option<&mut Rng>) -> Vec<f32> {
    let sz = d.channels * d.height * d.width;
    let mut x = Vec::with_capacity(idx.len() * sz);
    for &i in idx {
        x.extend_from_slice(&d.images[i * sz..(i + 1) * sz]);
    }
    if let Some(r) = flip {
        let which: Vec<bool> = idx.iter().map(|_| r.uniform() < 0.5).collect();
        data::hflip(&mut x, idx.len(), d.channels, d.height, d.width, &which);
    }
    x
}

/// Stage 1 forward: per-image positive probability and per-tile scores.
fn stage1_scores(m: &Sequential, d: &Dataset, cfg: &Cfg) -> (Vec<f32>, Vec<Vec<f32>>, Vec<(usize, usize)>) {
    let _g = pretensor::no_grad();
    let (c, h, w) = (d.channels, d.height, d.width);
    let mut img_p = Vec::with_capacity(d.len());
    let mut tile_s = Vec::with_capacity(d.len());
    let mut pos_all = Vec::new();
    let idx: Vec<usize> = (0..d.len()).collect();
    for chunk in idx.chunks(32) {
        let x = gather(d, chunk, None);
        let (tiles, pos) = data::extract_tiles(&x, chunk.len(), c, h, w, cfg.tile, cfg.stride);
        let t = pos.len();
        let logits = m.forward(&Tensor::new(tiles, &[chunk.len() * t, c, cfg.tile, cfg.tile]));
        let (pooled, _) = ops::mil_topk(&logits, t, cfg.k, cfg.pos);
        let p = metrics::softmax(&pooled);
        let tp = metrics::softmax(&logits);
        for i in 0..chunk.len() {
            img_p.push(p[i * 2 + cfg.pos]);
            tile_s.push((0..t).map(|j| tp[(i * t + j) * 2 + cfg.pos]).collect());
        }
        pos_all = pos;
    }
    (img_p, tile_s, pos_all)
}

/// Pick the 3 best tiles, skipping any that overlap a chosen one by > 25% (spread out).
fn select_regions(scores: &[f32], pos: &[(usize, usize)], tile: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    let mut chosen: Vec<usize> = Vec::new();
    for &i in &order {
        let ok = chosen.iter().all(|&j| {
            let oy = (tile as isize - (pos[i].0 as isize - pos[j].0 as isize).abs()).max(0) as f32;
            let ox = (tile as isize - (pos[i].1 as isize - pos[j].1 as isize).abs()).max(0) as f32;
            oy * ox / (tile * tile) as f32 <= 0.25
        });
        if ok {
            chosen.push(i);
        }
        if chosen.len() == 3 {
            break;
        }
    }
    while chosen.len() < 3 {
        chosen.push(order[chosen.len()]);
    }
    chosen
}

/// Stage 2 inputs: 3 selected tiles + overview, stacked as channels [N, 4C, tile, tile].
fn stage2_inputs(d: &Dataset, tile_scores: &[Vec<f32>], pos: &[(usize, usize)], cfg: &Cfg) -> (Vec<f32>, Vec<Vec<usize>>) {
    let (c, h, w, t) = (d.channels, d.height, d.width, cfg.tile);
    let overview = data::downsample(&d.images, d.len(), c, h, w, t);
    let per = 4 * c * t * t;
    let mut out = vec![0f32; d.len() * per];
    let mut sel_all = Vec::with_capacity(d.len());
    for i in 0..d.len() {
        let sel = select_regions(&tile_scores[i], pos, t);
        let img = &d.images[i * c * h * w..(i + 1) * c * h * w];
        let dst = &mut out[i * per..(i + 1) * per];
        for (slot, &ti) in sel.iter().enumerate() {
            let (y0, x0) = pos[ti];
            for ch in 0..c {
                for dy in 0..t {
                    let src = &img[ch * h * w + (y0 + dy) * w + x0..ch * h * w + (y0 + dy) * w + x0 + t];
                    let o = ((slot * c + ch) * t + dy) * t;
                    dst[o..o + t].copy_from_slice(src);
                }
            }
        }
        dst[3 * c * t * t..].copy_from_slice(&overview[i * c * t * t..(i + 1) * c * t * t]);
        sel_all.push(sel);
    }
    (out, sel_all)
}

fn class_weights(labels: &[usize], k: usize) -> Vec<f32> {
    let mut cnt = vec![0usize; k];
    labels.iter().for_each(|&l| cnt[l] += 1);
    let n = labels.len() as f32;
    cnt.iter().map(|&c| n / (k as f32 * c.max(1) as f32)).collect()
}

fn snapshot(ps: &[Tensor]) -> Vec<Vec<f32>> {
    ps.iter().map(|p| p.to_vec()).collect()
}

fn restore(ps: &[Tensor], w: &[Vec<f32>]) {
    for (p, v) in ps.iter().zip(w) {
        p.update(|d, _| d.copy_from_slice(v));
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).map(|i| args[i + 1].clone());
    let num = |k: &str, d: f64| get(k).map(|v| v.parse::<f64>().unwrap()).unwrap_or(d);
    let target = args.get(1).filter(|a| !a.starts_with("--")).cloned().unwrap_or_else(|| "breastmnist_128".into());
    let path = if target.ends_with(".npz") && PathBuf::from(&target).exists() {
        PathBuf::from(&target)
    } else {
        data::download_medmnist(&target).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1)
        })
    };
    let cfg = Cfg { tile: num("--tile", 32.0) as usize, stride: num("--stride", 16.0) as usize, k: num("--k", 4.0) as usize, pos: num("--positive", 0.0) as usize };
    let (e1, e2) = (num("--epochs1", 20.0) as usize, num("--epochs2", 20.0) as usize);
    let batch = num("--batch", 32.0) as usize;
    let lr = num("--lr", 1e-3) as f32;
    let seed = num("--seed", 0.0) as u64;
    let min_sens = num("--min-sens", 0.0);
    let n_reports = num("--reports", 10.0) as usize;
    assert!(cfg.tile % 4 == 0, "tile must be divisible by 4");

    let t_load = Instant::now();
    let mut train = data::load_medmnist(&path, "train").unwrap();
    let mut val = data::load_medmnist(&path, "val").unwrap();
    let mut test = data::load_medmnist(&path, "test").unwrap();
    for d in [&mut train, &mut val, &mut test] {
        d.normalize(0.5, 0.5);
    }
    let load_s = t_load.elapsed().as_secs_f64();
    let rss_after_load = peak_rss_mb();
    let classes = [&train, &val, &test].iter().flat_map(|d| d.labels.iter()).max().unwrap() + 1;
    assert_eq!(classes, 2, "this pipeline is for binary datasets (e.g. BreastMNIST)");
    let (c, h, w) = (train.channels, train.height, train.width);
    assert!(h % cfg.tile == 0 && w % cfg.tile == 0, "image side must be a multiple of --tile (use breastmnist_64/_128/_224)");
    let weights = class_weights(&train.labels, 2);
    let is_pos = |d: &Dataset| d.labels.iter().map(|&l| l == cfg.pos).collect::<Vec<bool>>();
    let name = path.file_stem().unwrap().to_string_lossy().to_string();
    println!(
        "{name}: train {} / val {} / test {} images, {c}x{h}x{w} | positive class {} | class weights {:?} | Accelerate: {} | {} threads",
        train.len(), val.len(), test.len(), cfg.pos, weights, numpre::blas_enabled(), rayon::current_num_threads()
    );
    let mut rng = Rng::new(seed);

    // ---------------- Stage 1: tile scorer trained with MIL
    let m1 = nn::small_cnn(c, 2, cfg.tile, &mut rng);
    let p1 = m1.parameters();
    let mut opt1 = Adam::new(p1.clone(), lr);
    let mut best1 = (f64::NEG_INFINITY, 0usize, snapshot(&p1));
    let t1 = Instant::now();
    for ep in 1..=e1 {
        let mut order: Vec<usize> = (0..train.len()).collect();
        rng.shuffle(&mut order);
        for chunk in order.chunks(batch) {
            let x = gather(&train, chunk, Some(&mut rng));
            let (tiles, pos) = data::extract_tiles(&x, chunk.len(), c, h, w, cfg.tile, cfg.stride);
            let t = pos.len();
            let logits = m1.forward(&Tensor::new(tiles, &[chunk.len() * t, c, cfg.tile, cfg.tile]));
            let (pooled, _) = ops::mil_topk(&logits, t, cfg.k, cfg.pos);
            let y: Vec<usize> = chunk.iter().map(|&i| train.labels[i]).collect();
            let loss = ops::cross_entropy_weighted(&pooled, &y, &weights);
            opt1.zero_grad();
            loss.backward();
            opt1.step();
        }
        let (vp, _, _) = stage1_scores(&m1, &val, &cfg);
        let auc = metrics::roc_auc(&vp, &is_pos(&val)).unwrap_or(f64::NAN);
        if auc > best1.0 {
            best1 = (auc, ep, snapshot(&p1));
        }
        println!("stage 1 epoch {ep:>2}: val AUC {auc:.3}{}", if best1.1 == ep { " *" } else { "" });
    }
    let stage1_s = t1.elapsed().as_secs_f64();
    restore(&p1, &best1.2);

    let (_trp, tr_tiles, pos) = stage1_scores(&m1, &train, &cfg);
    let (vp1, va_tiles, _) = stage1_scores(&m1, &val, &cfg);
    let (tp1, te_tiles, _) = stage1_scores(&m1, &test, &cfg);

    // ---------------- Stage 2: classifier on selected regions + overview
    let (x2_tr, _) = stage2_inputs(&train, &tr_tiles, &pos, &cfg);
    let (x2_va, _) = stage2_inputs(&val, &va_tiles, &pos, &cfg);
    let (x2_te, sel_te) = stage2_inputs(&test, &te_tiles, &pos, &cfg);
    let c2 = 4 * c;
    let per = c2 * cfg.tile * cfg.tile;
    let m2 = nn::small_cnn(c2, 2, cfg.tile, &mut rng);
    let p2 = m2.parameters();
    let mut opt2 = Adam::new(p2.clone(), lr);
    let predict2 = |m: &Sequential, x: &[f32], n: usize| -> Vec<f32> {
        let _g = pretensor::no_grad();
        let mut out = Vec::with_capacity(n);
        for s in (0..n).step_by(128) {
            let e = (s + 128).min(n);
            let p = metrics::softmax(&m.forward(&Tensor::new(x[s * per..e * per].to_vec(), &[e - s, c2, cfg.tile, cfg.tile])));
            out.extend((0..e - s).map(|i| p[i * 2 + cfg.pos]));
        }
        out
    };
    let mut best2 = (f64::NEG_INFINITY, 0usize, snapshot(&p2));
    let t2 = Instant::now();
    for ep in 1..=e2 {
        let mut order: Vec<usize> = (0..train.len()).collect();
        rng.shuffle(&mut order);
        for chunk in order.chunks(batch) {
            let mut x = Vec::with_capacity(chunk.len() * per);
            for &i in chunk {
                x.extend_from_slice(&x2_tr[i * per..(i + 1) * per]);
            }
            let y: Vec<usize> = chunk.iter().map(|&i| train.labels[i]).collect();
            let loss = ops::cross_entropy_weighted(&m2.forward(&Tensor::new(x, &[chunk.len(), c2, cfg.tile, cfg.tile])), &y, &weights);
            opt2.zero_grad();
            loss.backward();
            opt2.step();
        }
        let auc = metrics::roc_auc(&predict2(&m2, &x2_va, val.len()), &is_pos(&val)).unwrap_or(f64::NAN);
        if auc > best2.0 {
            best2 = (auc, ep, snapshot(&p2));
        }
        println!("stage 2 epoch {ep:>2}: val AUC {auc:.3}{}", if best2.1 == ep { " *" } else { "" });
    }
    let stage2_s = t2.elapsed().as_secs_f64();
    restore(&p2, &best2.2);

    // ---------------- Thresholds on validation, evaluation on test
    let vp2 = predict2(&m2, &x2_va, val.len());
    let thr1 = metrics::choose_threshold(&vp1, &is_pos(&val), min_sens);
    let thr2 = metrics::choose_threshold(&vp2, &is_pos(&val), min_sens);
    let tp2 = predict2(&m2, &x2_te, test.len());
    let yt = is_pos(&test);
    let auc1 = metrics::roc_auc(&tp1, &yt).unwrap_or(f64::NAN);
    let auc2 = metrics::roc_auc(&tp2, &yt).unwrap_or(f64::NAN);
    let (se1, sp1, ac1) = metrics::at_threshold(&tp1, &yt, thr1);
    let (se2, sp2, ac2) = metrics::at_threshold(&tp2, &yt, thr2);

    // End-to-end inference time on the test set (stage 1 + selection + stage 2)
    let t_inf = Instant::now();
    let (_, tt, pp) = stage1_scores(&m1, &test, &cfg);
    let (xi, _) = stage2_inputs(&test, &tt, &pp, &cfg);
    std::hint::black_box(predict2(&m2, &xi, test.len()));
    let infer_ms = t_inf.elapsed().as_secs_f64() * 1e3;

    println!("\nTest set (n = {}, positive = class {}):", test.len(), cfg.pos);
    println!("  stage 1 only (MIL)      AUC {auc1:.3} | at val threshold {thr1:.3}: sensitivity {se1:.3}, specificity {sp1:.3}, accuracy {ac1:.3}");
    println!("  two-stage (MAPLE-style) AUC {auc2:.3} | at val threshold {thr2:.3}: sensitivity {se2:.3}, specificity {sp2:.3}, accuracy {ac2:.3}");
    println!("  training: stage 1 {stage1_s:.1} s, stage 2 {stage2_s:.1} s | inference {:.2} ms/image | peak memory {:.0} MB", infer_ms / test.len() as f64, peak_rss_mb());

    // Structured reports for the first test cases
    let out_dir = PathBuf::from(get("--out-dir").unwrap_or_else(|| ".".into()));
    std::fs::create_dir_all(&out_dir).ok();
    let mut rep = String::from("MAPLE-style breast pipeline - sample structured reports (research only, not diagnostic)\n\n");
    for i in 0..n_reports.min(test.len()) {
        let p = tp2[i];
        let call = if p >= thr2 { "SUSPICIOUS - refer for radiologist review" } else { "Low suspicion" };
        rep += &format!("Case {i}: probability of class {} = {p:.3} (threshold {thr2:.3}) -> {call}\n", cfg.pos);
        for (r, &ti) in sel_te[i].iter().enumerate() {
            let (y, x) = pos[ti];
            rep += &format!("  region {}: x {x}-{}, y {y}-{}, tile score {:.3}\n", r + 1, x + cfg.tile, y + cfg.tile, te_tiles[i][ti]);
        }
        rep += &format!("  ground truth: class {}\n\n", test.labels[i]);
    }
    std::fs::write(out_dir.join(format!("{name}_pretensor_reports.txt")), &rep).unwrap();

    let json = format!(
        "{{\"lib\":\"pretensor\",\"dataset\":\"{name}\",\"positive\":{},\"tile\":{},\"stride\":{},\"k\":{},\"epochs1\":{e1},\"epochs2\":{e2},\"batch\":{batch},\"lr\":{lr},\"seed\":{seed},\"threads\":{},\"accelerate\":{},\
\"stage1_val_auc\":{:.4},\"stage2_val_auc\":{:.4},\"stage1_test_auc\":{auc1:.4},\"stage2_test_auc\":{auc2:.4},\"thr1\":{thr1:.4},\"thr2\":{thr2:.4},\
\"stage1_sens\":{se1:.4},\"stage1_spec\":{sp1:.4},\"stage1_acc\":{ac1:.4},\"stage2_sens\":{se2:.4},\"stage2_spec\":{sp2:.4},\"stage2_acc\":{ac2:.4},\
\"stage1_train_s\":{stage1_s:.3},\"stage2_train_s\":{stage2_s:.3},\"infer_ms_per_image\":{:.4},\"peak_rss_mb\":{:.1},\"rss_after_load_mb\":{rss_after_load:.1},\"load_s\":{load_s:.3},\"n_test\":{}}}",
        cfg.pos, cfg.tile, cfg.stride, cfg.k, rayon::current_num_threads(), numpre::blas_enabled(), best1.0, best2.0,
        infer_ms / test.len() as f64, peak_rss_mb(), test.len()
    );
    println!("{json}");
    if let Some(p) = get("--json") {
        std::fs::write(p, json + "\n").unwrap();
    }
}
