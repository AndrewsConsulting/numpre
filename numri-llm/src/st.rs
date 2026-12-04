//! Minimal safetensors reader: memory-maps every `*.safetensors` file in a
//! directory (handles sharded checkpoints) and converts tensors to f32 on demand.
//! Format: 8-byte little-endian header length, JSON header, raw tensor bytes.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;
use serde_json::Value;

pub struct TensorInfo {
    file: usize,
    dtype: String,
    pub shape: Vec<usize>,
    start: usize,
    end: usize,
}

pub struct SafeTensors {
    maps: Vec<Mmap>,
    pub tensors: HashMap<String, TensorInfo>,
}

impl SafeTensors {
    pub fn open_dir(dir: &Path) -> Result<Self, String> {
        let mut files: Vec<_> = std::fs::read_dir(dir)
            .map_err(|e| format!("cannot read {}: {e}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().map(|x| x == "safetensors").unwrap_or(false))
            .collect();
        files.sort();
        if files.is_empty() {
            return Err(format!("no .safetensors files in {}", dir.display()));
        }
        let mut st = SafeTensors { maps: Vec::new(), tensors: HashMap::new() };
        for path in files {
            let f = File::open(&path).map_err(|e| e.to_string())?;
            // SAFETY: the file is opened read-only and not modified while mapped.
            let map = unsafe { Mmap::map(&f) }.map_err(|e| e.to_string())?;
            if map.len() < 8 {
                return Err(format!("{} is too small", path.display()));
            }
            let n = u64::from_le_bytes(map[..8].try_into().unwrap()) as usize;
            let header: Value = serde_json::from_slice(&map[8..8 + n]).map_err(|e| e.to_string())?;
            let base = 8 + n;
            let idx = st.maps.len();
            for (name, info) in header.as_object().ok_or("bad header")? {
                if name == "__metadata__" {
                    continue;
                }
                let offs = info["data_offsets"].as_array().ok_or("missing data_offsets")?;
                st.tensors.insert(
                    name.clone(),
                    TensorInfo {
                        file: idx,
                        dtype: info["dtype"].as_str().unwrap_or("").to_string(),
                        shape: info["shape"].as_array().ok_or("missing shape")?.iter().map(|v| v.as_u64().unwrap() as usize).collect(),
                        start: base + offs[0].as_u64().unwrap() as usize,
                        end: base + offs[1].as_u64().unwrap() as usize,
                    },
                );
            }
            st.maps.push(map);
        }
        Ok(st)
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn shape(&self, name: &str) -> Result<&[usize], String> {
        Ok(&self.tensors.get(name).ok_or_else(|| format!("tensor {name} not found"))?.shape)
    }

    /// Read a tensor as f32 (converting BF16 / F16 / F32).
    pub fn f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let t = self.tensors.get(name).ok_or_else(|| format!("tensor {name} not found"))?;
        let b = &self.maps[t.file][t.start..t.end];
        let out = match t.dtype.as_str() {
            "F32" => b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            "BF16" => b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
            "F16" => b.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            d => return Err(format!("tensor {name}: unsupported dtype {d}")),
        };
        Ok(out)
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, m) => {
            // subnormal: normalise
            let mut e = 127 - 15 + 1;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
        (31, 0) => sign | 0x7f80_0000,
        (31, m) => sign | 0x7f80_0000 | (m << 13),
        (e, m) => sign | ((e + 127 - 15) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

#[cfg(test)]
mod tests {
    #[test]
    fn f16_conversion() {
        assert_eq!(super::f16_to_f32(0x3c00), 1.0);
        assert_eq!(super::f16_to_f32(0xc000), -2.0);
        assert_eq!(super::f16_to_f32(0x7bff), 65504.0);
        assert!((super::f16_to_f32(0x0001) - 5.960_464_5e-8).abs() < 1e-12);
    }
}
