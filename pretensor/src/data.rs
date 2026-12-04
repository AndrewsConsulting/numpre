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

// ---------------------------------------------------------------- NumPy .npy / .npz

/// A NumPy array read from a `.npy` blob: values as f64 plus its shape.
pub struct NpyArray {
    pub shape: Vec<usize>,
    pub data: Vec<f64>,
}

/// Parse one `.npy` blob (format versions 1–3; little-endian u1/i1/u2/i2/u4/i4/u8/i8/f4/f8/bool, C order).
pub fn parse_npy(b: &[u8]) -> Result<NpyArray, String> {
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err("not a .npy file".into());
    }
    let (hlen, start) = match b[6] {
        1 => (u16::from_le_bytes([b[8], b[9]]) as usize, 10),
        2 | 3 => (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12),
        v => return Err(format!("unsupported .npy version {v}")),
    };
    let header = std::str::from_utf8(&b[start..start + hlen]).map_err(|_| "bad .npy header")?;
    let field = |key: &str| -> Result<String, String> {
        let i = header.find(&format!("'{key}'")).ok_or(format!(".npy header has no {key}"))?;
        let rest = &header[i + key.len() + 2..];
        let rest = rest[rest.find(':').ok_or("bad header")? + 1..].trim_start();
        let end = if rest.starts_with('(') { rest.find(')').ok_or("bad shape")? + 1 } else { rest.find(',').unwrap_or(rest.len()) };
        Ok(rest[..end].trim().trim_matches('\'').to_string())
    };
    let descr = field("descr")?;
    if field("fortran_order")? == "True" {
        return Err("Fortran-ordered arrays are not supported".into());
    }
    let shape: Vec<usize> = field("shape")?
        .trim_matches(|c| c == '(' || c == ')')
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse::<usize>().map_err(|_| format!("bad shape entry {s}")))
        .collect::<Result<_, _>>()?;
    let n: usize = shape.iter().product();
    let body = &b[start + hlen..];
    macro_rules! read {
        ($t:ty, $sz:expr) => {{
            if body.len() < n * $sz {
                return Err("truncated .npy data".into());
            }
            body[..n * $sz].chunks_exact($sz).map(|c| <$t>::from_le_bytes(c.try_into().unwrap()) as f64).collect()
        }};
    }
    let data: Vec<f64> = match descr.as_str() {
        "|u1" | "<u1" | "|b1" => body[..n].iter().map(|&v| v as f64).collect(),
        "|i1" | "<i1" => body[..n].iter().map(|&v| v as i8 as f64).collect(),
        "<u2" => read!(u16, 2),
        "<i2" => read!(i16, 2),
        "<u4" => read!(u32, 4),
        "<i4" => read!(i32, 4),
        "<u8" => read!(u64, 8),
        "<i8" => read!(i64, 8),
        "<f4" => read!(f32, 4),
        "<f8" => read!(f64, 8),
        d => return Err(format!("unsupported .npy dtype {d}")),
    };
    Ok(NpyArray { shape, data })
}

/// Read every array in a `.npz` (plain or compressed) by name.
pub fn load_npz(path: &Path) -> Result<std::collections::HashMap<String, NpyArray>, String> {
    let f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut z = zip::ZipArchive::new(f).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = std::collections::HashMap::new();
    for i in 0..z.len() {
        let mut entry = z.by_index(i).map_err(|e| e.to_string())?;
        let name = entry.name().map_err(|e| e.to_string())?.trim_end_matches(".npy").to_string();
        let mut buf = Vec::new();
        entry.read_to_end(&mut buf).map_err(|e| e.to_string())?;
        out.insert(name.clone(), parse_npy(&buf).map_err(|e| format!("{name}: {e}"))?);
    }
    Ok(out)
}

/// Load one split ("train", "val" or "test") of a MedMNIST 2D `.npz`
/// (e.g. `pneumoniamnist.npz`): images N×H×W (gray) or N×H×W×3 (RGB), uint8.
/// Multi-label sets (ChestMNIST) are not supported.
pub fn load_medmnist(path: &Path, split: &str) -> Result<Dataset, String> {
    let mut arrays = load_npz(path)?;
    let x = arrays.remove(&format!("{split}_images")).ok_or(format!("{split}_images not in {}", path.display()))?;
    let y = arrays.remove(&format!("{split}_labels")).ok_or(format!("{split}_labels not in {}", path.display()))?;
    let (n, h, w, c) = match x.shape.as_slice() {
        [n, h, w] => (*n, *h, *w, 1),
        [n, h, w, 3] => (*n, *h, *w, 3),
        s => return Err(format!("unsupported image shape {s:?} (2D MedMNIST expected)")),
    };
    if y.shape.len() == 2 && y.shape[1] != 1 {
        return Err("multi-label datasets (like ChestMNIST) are not supported".into());
    }
    if y.data.len() != n {
        return Err("image and label counts differ".into());
    }
    let mut images = Vec::with_capacity(n * c * h * w);
    for i in 0..n {
        let img = &x.data[i * h * w * c..(i + 1) * h * w * c];
        for ch in 0..c {
            images.extend((0..h * w).map(|p| (img[p * c + ch] / 255.0) as f32)); // HWC -> CHW
        }
    }
    let labels: Vec<usize> = y.data.iter().map(|&v| v as usize).collect();
    let k = labels.iter().max().map(|m| m + 1).unwrap_or(0);
    Ok(Dataset { images, labels, channels: c, height: h, width: w, classes: (0..k).map(|i| i.to_string()).collect() })
}

// ---------------------------------------------------------------- MedMNIST download

/// Official MedMNIST v2/v3 distribution on Zenodo (record 10519652). Set
/// `PRETENSOR_MEDMNIST_URL` to use a mirror (files must keep their names).
pub const MEDMNIST_URL: &str = "https://zenodo.org/records/10519652/files";

/// The 2D MedMNIST datasets this loader supports (ChestMNIST is multi-label).
/// Append `_64`, `_128` or `_224` for the larger MedMNIST+ versions.
pub const MEDMNIST_2D: &[&str] = &[
    "pathmnist", "dermamnist", "octmnist", "pneumoniamnist", "retinamnist", "breastmnist",
    "bloodmnist", "tissuemnist", "organamnist", "organcmnist", "organsmnist",
];

/// Where downloads go: `$MEDMNIST_ROOT` or `~/.medmnist` (shared with the Python package).
pub fn medmnist_dir() -> std::path::PathBuf {
    if let Some(d) = std::env::var_os("MEDMNIST_ROOT") {
        return d.into();
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).unwrap_or_else(|| ".".into());
    std::path::PathBuf::from(home).join(".medmnist")
}

fn valid_medmnist(path: &Path) -> bool {
    load_npz(path)
        .map(|a| ["train", "val", "test"].iter().all(|s| a.contains_key(&format!("{s}_images")) && a.contains_key(&format!("{s}_labels"))))
        .unwrap_or(false)
}

/// Download `<name>.npz` (e.g. "pneumoniamnist") into [`medmnist_dir`] unless a
/// valid copy is already there. Pure Rust (HTTPS via `ureq`). Returns the path.
#[cfg(feature = "download")]
pub fn download_medmnist(name: &str) -> Result<std::path::PathBuf, String> {
    use std::io::Write;
    let name = name.trim_end_matches(".npz").to_lowercase();
    // MedMNIST+ larger sizes are published as <name>_64 / _128 / _224
    let base_name = match name.rsplit_once('_') {
        Some((b, sz)) if ["64", "128", "224"].contains(&sz) => b,
        _ => name.as_str(),
    };
    if !MEDMNIST_2D.contains(&base_name) {
        return Err(format!("unknown or unsupported dataset '{name}'; choose one of: {}", MEDMNIST_2D.join(", ")));
    }
    let dir = medmnist_dir();
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let dest = dir.join(format!("{name}.npz"));
    if dest.exists() && valid_medmnist(&dest) {
        return Ok(dest);
    }
    let base = std::env::var("PRETENSOR_MEDMNIST_URL").unwrap_or_else(|_| MEDMNIST_URL.to_string());
    let url = format!("{}/{name}.npz?download=1", base.trim_end_matches('/'));
    eprintln!("downloading {url}");
    let resp = ureq::get(&url).call().map_err(|e| format!("download failed: {e}"))?;
    let mut reader = resp.into_body().into_reader();
    let tmp = dir.join(format!("{name}.npz.part"));
    let mut f = File::create(&tmp).map_err(|e| e.to_string())?;
    let mut buf = vec![0u8; 1 << 16];
    let mut total = 0usize;
    loop {
        let n = reader.read(&mut buf).map_err(|e| format!("download interrupted: {e}"))?;
        if n == 0 {
            break;
        }
        f.write_all(&buf[..n]).map_err(|e| e.to_string())?;
        total += n;
    }
    drop(f);
    if !valid_medmnist(&tmp) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("downloaded {total} bytes but the file is not a valid MedMNIST .npz"));
    }
    std::fs::rename(&tmp, &dest).map_err(|e| e.to_string())?;
    eprintln!("saved {} ({:.1} MB)", dest.display(), total as f64 / 1e6);
    Ok(dest)
}

// ---------------------------------------------------------------- regions (for two-stage pipelines)

/// Cut each image of `x` [N,C,H,W] into tile×tile patches every `stride`
/// pixels. Returns patches [N*T, C, tile, tile] (image-major) and the
/// top-left (y, x) of each of the T patches.
pub fn extract_tiles(x: &[f32], n: usize, c: usize, h: usize, w: usize, tile: usize, stride: usize) -> (Vec<f32>, Vec<(usize, usize)>) {
    assert!(tile <= h && tile <= w && stride >= 1);
    let mut pos = Vec::new();
    for y in (0..=h - tile).step_by(stride) {
        for xx in (0..=w - tile).step_by(stride) {
            pos.push((y, xx));
        }
    }
    let t = pos.len();
    let mut out = vec![0f32; n * t * c * tile * tile];
    use rayon::prelude::*;
    out.par_chunks_mut(c * tile * tile).enumerate().for_each(|(k, dst)| {
        let (i, ti) = (k / t, k % t);
        let (y0, x0) = pos[ti];
        for ch in 0..c {
            let plane = &x[(i * c + ch) * h * w..(i * c + ch + 1) * h * w];
            for dy in 0..tile {
                let src = &plane[(y0 + dy) * w + x0..(y0 + dy) * w + x0 + tile];
                dst[(ch * tile + dy) * tile..(ch * tile + dy + 1) * tile].copy_from_slice(src);
            }
        }
    });
    (out, pos)
}

/// Area-average downsample [N,C,H,W] -> [N,C,out,out] (H and W must be multiples of `out`).
pub fn downsample(x: &[f32], n: usize, c: usize, h: usize, w: usize, out: usize) -> Vec<f32> {
    assert!(h % out == 0 && w % out == 0, "downsample needs H, W divisible by {out}");
    let (fy, fx) = (h / out, w / out);
    let mut o = vec![0f32; n * c * out * out];
    for p in 0..n * c {
        let plane = &x[p * h * w..(p + 1) * h * w];
        for y in 0..out {
            for xx in 0..out {
                let mut s = 0f32;
                for dy in 0..fy {
                    for dx in 0..fx {
                        s += plane[(y * fy + dy) * w + xx * fx + dx];
                    }
                }
                o[(p * out + y) * out + xx] = s / (fy * fx) as f32;
            }
        }
    }
    o
}

/// Mirror selected images left-right in place ([N,C,H,W]); a light augmentation.
pub fn hflip(x: &mut [f32], n: usize, c: usize, h: usize, w: usize, which: &[bool]) {
    for i in 0..n {
        if !which[i] {
            continue;
        }
        for row in x[i * c * h * w..(i + 1) * c * h * w].chunks_mut(w) {
            row.reverse();
        }
    }
}
