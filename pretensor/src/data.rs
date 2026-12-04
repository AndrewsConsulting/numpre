//! Image datasets: MNIST-style IDX files, folders of PNG/JPEG images, and a
//! synthetic shapes set for quick tests. Images are stored as f32 NCHW in [0, 1].

use std::fs::File;
use std::io::Read;
use std::path::Path;

use crate::tensor::{Rng, Tensor};

pub struct Dataset {
    /// Pixels, [N, C, H, W] flattened, values in [0, 1] (or normalised).
    pub images: Vec<f32>,
    pub labels: Vec<usize>,
    pub channels: usize,
    pub height: usize,
    pub width: usize,
    pub classes: Vec<String>,
}

impl Dataset {
    pub fn len(&self) -> usize {
        self.labels.len()
    }
    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }
    fn image_size(&self) -> usize {
        self.channels * self.height * self.width
    }

    /// Subtract `mean` and divide by `std` (per dataset, like torchvision's Normalize).
    pub fn normalize(&mut self, mean: f32, std: f32) {
        self.images.iter_mut().for_each(|v| *v = (*v - mean) / std);
    }

    /// Mini-batches as (images [B,C,H,W], labels). Shuffled if `rng` is given.
    pub fn batches(&self, batch: usize, rng: Option<&mut Rng>) -> Vec<(Tensor, Vec<usize>)> {
        let mut idx: Vec<usize> = (0..self.len()).collect();
        if let Some(r) = rng {
            r.shuffle(&mut idx);
        }
        let sz = self.image_size();
        idx.chunks(batch)
            .map(|chunk| {
                let mut x = Vec::with_capacity(chunk.len() * sz);
                for &i in chunk {
                    x.extend_from_slice(&self.images[i * sz..(i + 1) * sz]);
                }
                let y = chunk.iter().map(|&i| self.labels[i]).collect();
                (Tensor::new(x, &[chunk.len(), self.channels, self.height, self.width]), y)
            })
            .collect()
    }

    /// Split off the last `fraction` of the data (after an optional shuffle) as a test set.
    pub fn split(mut self, fraction: f32, rng: &mut Rng) -> (Dataset, Dataset) {
        let n = self.len();
        let mut idx: Vec<usize> = (0..n).collect();
        rng.shuffle(&mut idx);
        let n_test = ((n as f32) * fraction).round() as usize;
        let sz = self.image_size();
        let take = |ids: &[usize], d: &Dataset| -> (Vec<f32>, Vec<usize>) {
            let mut x = Vec::with_capacity(ids.len() * sz);
            for &i in ids {
                x.extend_from_slice(&d.images[i * sz..(i + 1) * sz]);
            }
            (x, ids.iter().map(|&i| d.labels[i]).collect())
        };
        let (tx, ty) = take(&idx[n - n_test..], &self);
        let (rx, ry) = take(&idx[..n - n_test], &self);
        let test = Dataset { images: tx, labels: ty, channels: self.channels, height: self.height, width: self.width, classes: self.classes.clone() };
        self.images = rx;
        self.labels = ry;
        (self, test)
    }
}

fn read_maybe_gz(path: &Path) -> std::io::Result<Vec<u8>> {
    let mut raw = Vec::new();
    File::open(path)?.read_to_end(&mut raw)?;
    if raw.starts_with(&[0x1f, 0x8b]) {
        let mut out = Vec::new();
        flate2::read::GzDecoder::new(&raw[..]).read_to_end(&mut out)?;
        Ok(out)
    } else {
        Ok(raw)
    }
}

fn be32(b: &[u8], i: usize) -> usize {
    u32::from_be_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]) as usize
}

/// Load an MNIST / Fashion-MNIST pair of IDX files (plain or `.gz`).
pub fn load_idx(images: &Path, labels: &Path) -> Result<Dataset, String> {
    let ib = read_maybe_gz(images).map_err(|e| format!("{}: {e}", images.display()))?;
    let lb = read_maybe_gz(labels).map_err(|e| format!("{}: {e}", labels.display()))?;
    if ib.len() < 16 || be32(&ib, 0) != 2051 {
        return Err(format!("{} is not an IDX image file", images.display()));
    }
    if lb.len() < 8 || be32(&lb, 0) != 2049 {
        return Err(format!("{} is not an IDX label file", labels.display()));
    }
    let (n, h, w) = (be32(&ib, 4), be32(&ib, 8), be32(&ib, 12));
    if be32(&lb, 4) != n || ib.len() < 16 + n * h * w || lb.len() < 8 + n {
        return Err("image and label files do not match".into());
    }
    let images = ib[16..16 + n * h * w].iter().map(|&p| p as f32 / 255.0).collect();
    let labels: Vec<usize> = lb[8..8 + n].iter().map(|&l| l as usize).collect();
    let k = labels.iter().max().map(|m| m + 1).unwrap_or(0);
    Ok(Dataset { images, labels, channels: 1, height: h, width: w, classes: (0..k).map(|i| i.to_string()).collect() })
}

/// Load `root/<class>/*.png|jpg` (like torchvision's ImageFolder), resized to h×w.
#[cfg(feature = "image")]
pub fn load_image_folder(root: &Path, h: usize, w: usize, grayscale: bool) -> Result<Dataset, String> {
    let mut classes: Vec<String> = std::fs::read_dir(root)
        .map_err(|e| format!("{}: {e}", root.display()))?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().is_dir())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    classes.sort();
    if classes.is_empty() {
        return Err(format!("{} has no class sub-folders", root.display()));
    }
    let c = if grayscale { 1 } else { 3 };
    let (mut images, mut labels) = (Vec::new(), Vec::new());
    for (ci, name) in classes.iter().enumerate() {
        let mut files: Vec<_> = std::fs::read_dir(root.join(name)).map_err(|e| e.to_string())?.filter_map(|e| e.ok()).map(|e| e.path()).collect();
        files.sort();
        for f in files {
            let ext = f.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
            if !matches!(ext.as_str(), "png" | "jpg" | "jpeg") {
                continue;
            }
            let img = image::open(&f).map_err(|e| format!("{}: {e}", f.display()))?;
            let img = img.resize_exact(w as u32, h as u32, image::imageops::FilterType::Triangle);
            if grayscale {
                let g = img.to_luma8();
                images.extend(g.as_raw().iter().map(|&p| p as f32 / 255.0));
            } else {
                // HWC -> CHW
                let rgb = img.to_rgb8();
                let raw = rgb.as_raw();
                for ch in 0..3 {
                    images.extend((0..h * w).map(|i| raw[i * 3 + ch] as f32 / 255.0));
                }
            }
            labels.push(ci);
        }
    }
    if labels.is_empty() {
        return Err("no PNG/JPEG images found".into());
    }
    Ok(Dataset { images, labels, channels: c, height: h, width: w, classes })
}

/// Synthetic 1×size×size images of three shapes (square, disc, cross) at
/// random positions and sizes, with noise. For testing without a download.
pub fn synthetic_shapes(n: usize, size: usize, rng: &mut Rng) -> Dataset {
    let mut images = vec![0f32; n * size * size];
    let mut labels = Vec::with_capacity(n);
    for i in 0..n {
        let class = rng.below(3);
        let img = &mut images[i * size * size..(i + 1) * size * size];
        let r = rng.range(size as f32 * 0.18, size as f32 * 0.32);
        let cx = rng.range(r + 1.0, size as f32 - r - 1.0);
        let cy = rng.range(r + 1.0, size as f32 - r - 1.0);
        for y in 0..size {
            for x in 0..size {
                let (dx, dy) = (x as f32 - cx, y as f32 - cy);
                let on = match class {
                    0 => dx.abs() <= r && dy.abs() <= r,
                    1 => dx * dx + dy * dy <= r * r,
                    _ => (dx.abs() <= r && dy.abs() <= r * 0.25) || (dy.abs() <= r && dx.abs() <= r * 0.25),
                };
                let noise = rng.range(-0.15, 0.15);
                img[y * size + x] = ((if on { 0.9 } else { 0.05 }) + noise).clamp(0.0, 1.0);
            }
        }
        labels.push(class);
    }
    Dataset { images, labels, channels: 1, height: size, width: size, classes: vec!["square".into(), "disc".into(), "cross".into()] }
}
