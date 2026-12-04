//! Decoder-only transformer (Llama family): RMSNorm, RoPE (incl. Llama-3
//! scaling), grouped-query attention, SwiGLU MLP, optional QKV bias (Qwen2),
//! tied or separate LM head. Matches Hugging Face `LlamaForCausalLM` /
//! `Qwen2ForCausalLM` numerics.

use std::path::Path;

use rayon::prelude::*;
use serde_json::Value;

use crate::quant::{QVec, Weight};
use crate::st::SafeTensors;

#[derive(Debug, Clone)]
pub struct Config {
    pub dim: usize,
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub max_pos: usize,
    pub tie: bool,
    rope_scaling: Option<(f32, f32, f32, f32)>, // factor, low, high, original_ctx
}

impl Config {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let txt = std::fs::read_to_string(dir.join("config.json")).map_err(|e| format!("config.json: {e}"))?;
        let v: Value = serde_json::from_str(&txt).map_err(|e| e.to_string())?;
        let u = |k: &str| v[k].as_u64().map(|x| x as usize);
        let f = |k: &str| v[k].as_f64();
        let dim = u("hidden_size").ok_or("hidden_size missing")?;
        let heads = u("num_attention_heads").ok_or("num_attention_heads missing")?;
        let act = v["hidden_act"].as_str().unwrap_or("silu");
        if act != "silu" {
            return Err(format!("unsupported activation {act}"));
        }
        let rs = &v["rope_scaling"];
        let rope_scaling = if rs.is_object() && rs["rope_type"].as_str().or(rs["type"].as_str()) == Some("llama3") {
            Some((
                rs["factor"].as_f64().unwrap_or(8.0) as f32,
                rs["low_freq_factor"].as_f64().unwrap_or(1.0) as f32,
                rs["high_freq_factor"].as_f64().unwrap_or(4.0) as f32,
                rs["original_max_position_embeddings"].as_f64().unwrap_or(8192.0) as f32,
            ))
        } else if rs.is_object() {
            return Err(format!("unsupported rope_scaling {rs}"));
        } else {
            None
        };
        Ok(Config {
            dim,
            hidden: u("intermediate_size").ok_or("intermediate_size missing")?,
            layers: u("num_hidden_layers").ok_or("num_hidden_layers missing")?,
            heads,
            kv_heads: u("num_key_value_heads").unwrap_or(heads),
            head_dim: u("head_dim").unwrap_or(dim / heads),
            vocab: u("vocab_size").ok_or("vocab_size missing")?,
            eps: f("rms_norm_eps").unwrap_or(1e-5) as f32,
            rope_theta: f("rope_theta").unwrap_or(10000.0) as f32,
            max_pos: u("max_position_embeddings").unwrap_or(4096),
            tie: v["tie_word_embeddings"].as_bool().unwrap_or(false),
            rope_scaling,
        })
    }

    /// RoPE inverse frequencies, with Llama-3 "smooth" long-context scaling.
    fn inv_freq(&self) -> Vec<f32> {
        let hd = self.head_dim;
        (0..hd / 2)
            .map(|j| {
                let f = 1.0 / (self.rope_theta as f64).powf(2.0 * j as f64 / hd as f64);
                let Some((factor, low, high, old)) = self.rope_scaling else { return f as f32 };
                let (factor, low, high, old) = (factor as f64, low as f64, high as f64, old as f64);
                let wavelen = 2.0 * std::f64::consts::PI / f;
                let (low_wl, high_wl) = (old / low, old / high);
                (if wavelen < high_wl {
                    f
                } else if wavelen > low_wl {
                    f / factor
                } else {
                    let smooth = (old / wavelen - low) / (high - low);
                    (1.0 - smooth) * f / factor + smooth * f
                }) as f32
            })
            .collect()
    }
}

struct Layer {
    attn_norm: Vec<f32>,
    wq: Weight,
    wk: Weight,
    wv: Weight,
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    wo: Weight,
    mlp_norm: Vec<f32>,
    w_gate: Weight,
    w_up: Weight,
    w_down: Weight,
}

pub struct Model {
    pub cfg: Config,
    embed: Weight,
    lm_head: Option<Weight>, // None => tied to embed
    layers: Vec<Layer>,
    norm: Vec<f32>,
    inv_freq: Vec<f32>,
    // KV cache: [layer][pos][kv_head][head_dim]
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    pub ctx: usize,
}

fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ms + eps).sqrt();
    for ((o, &v), &g) in out.iter_mut().zip(x).zip(w) {
        *o = v * r * g;
    }
}

/// HF "rotate_half" convention: pairs (i, i + hd/2).
fn rope(v: &mut [f32], head_dim: usize, pos: usize, inv_freq: &[f32]) {
    let half = head_dim / 2;
    for h in v.chunks_exact_mut(head_dim) {
        for j in 0..half {
            let (s, c) = (pos as f32 * inv_freq[j]).sin_cos();
            let (a, b) = (h[j], h[j + half]);
            h[j] = a * c - b * s;
            h[j + half] = b * c + a * s;
        }
    }
}

fn add_bias(x: &mut [f32], b: &Option<Vec<f32>>) {
    if let Some(b) = b {
        for (v, bb) in x.iter_mut().zip(b) {
            *v += bb;
        }
    }
}

impl Model {
    pub fn load(dir: &Path, quantize: bool, ctx: usize) -> Result<Self, String> {
        let cfg = Config::load(dir)?;
        let st = SafeTensors::open_dir(dir)?;
        let mat = |name: &str| -> Result<Weight, String> {
            let sh = st.shape(name)?.to_vec();
            if sh.len() != 2 {
                return Err(format!("{name}: expected 2-D, got {sh:?}"));
            }
            Ok(Weight::new(st.f32(name)?, sh[0], sh[1], quantize))
        };
        let vecf = |name: &str| st.f32(name);
        let opt = |name: &str| if st.has(name) { st.f32(name).map(Some) } else { Ok(None) };

        let embed = mat("model.embed_tokens.weight")?;
        let lm_head = if st.has("lm_head.weight") && !cfg.tie { Some(mat("lm_head.weight")?) } else { None };
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let p = format!("model.layers.{i}");
            layers.push(Layer {
                attn_norm: vecf(&format!("{p}.input_layernorm.weight"))?,
                wq: mat(&format!("{p}.self_attn.q_proj.weight"))?,
                wk: mat(&format!("{p}.self_attn.k_proj.weight"))?,
                wv: mat(&format!("{p}.self_attn.v_proj.weight"))?,
                bq: opt(&format!("{p}.self_attn.q_proj.bias"))?,
                bk: opt(&format!("{p}.self_attn.k_proj.bias"))?,
                bv: opt(&format!("{p}.self_attn.v_proj.bias"))?,
                wo: mat(&format!("{p}.self_attn.o_proj.weight"))?,
                mlp_norm: vecf(&format!("{p}.post_attention_layernorm.weight"))?,
                w_gate: mat(&format!("{p}.mlp.gate_proj.weight"))?,
                w_up: mat(&format!("{p}.mlp.up_proj.weight"))?,
                w_down: mat(&format!("{p}.mlp.down_proj.weight"))?,
            });
        }
        let norm = vecf("model.norm.weight")?;
        if embed.rows() != cfg.vocab || embed.cols() != cfg.dim {
            return Err(format!("embed_tokens is {}x{}, config says {}x{}", embed.rows(), embed.cols(), cfg.vocab, cfg.dim));
        }
        if let Some(h) = &lm_head {
            if h.cols() != cfg.dim {
                return Err("lm_head width does not match hidden_size".into());
            }
        }
        let ctx = ctx.min(cfg.max_pos).max(1);
        let kv = ctx * cfg.kv_heads * cfg.head_dim;
        Ok(Model {
            inv_freq: cfg.inv_freq(),
            k_cache: (0..cfg.layers).map(|_| vec![0.0; kv]).collect(),
            v_cache: (0..cfg.layers).map(|_| vec![0.0; kv]).collect(),
            cfg,
            embed,
            lm_head,
            layers,
            norm,
            ctx,
        })
    }

    pub fn weight_bytes(&self) -> usize {
        let l: usize = self
            .layers
            .iter()
            .map(|l| [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down].iter().map(|w| w.bytes()).sum::<usize>())
            .sum();
        l + self.embed.bytes() + self.lm_head.as_ref().map(|w| w.bytes()).unwrap_or(0)
    }
    pub fn kv_bytes(&self) -> usize {
        2 * self.cfg.layers * self.ctx * self.cfg.kv_heads * self.cfg.head_dim * 4
    }

    /// Run one token at position `pos`; returns logits over the vocabulary.
    pub fn forward(&mut self, token: usize, pos: usize) -> Vec<f32> {
        assert!(pos < self.ctx, "context length {} exceeded", self.ctx);
        let c = self.cfg.clone();
        let (hd, nh, nkv) = (c.head_dim, c.heads, c.kv_heads);
        let group = nh / nkv;
        let kvd = nkv * hd;

        let mut x = vec![0f32; c.dim];
        self.embed.row(token, &mut x);
        let mut h = vec![0f32; c.dim];
        let mut q = vec![0f32; nh * hd];
        let mut k = vec![0f32; kvd];
        let mut v = vec![0f32; kvd];
        let mut att = vec![0f32; nh * hd];
        let mut tmp = vec![0f32; c.dim];
        let mut g = vec![0f32; c.hidden];
        let mut u = vec![0f32; c.hidden];
        let scale = 1.0 / (hd as f32).sqrt();

        for (li, l) in self.layers.iter().enumerate() {
            // --- attention ---
            rmsnorm(&x, &l.attn_norm, c.eps, &mut h);
            let hq = QVec::from(&h);
            l.wq.matvec(&h, Some(&hq), &mut q);
            l.wk.matvec(&h, Some(&hq), &mut k);
            l.wv.matvec(&h, Some(&hq), &mut v);
            add_bias(&mut q, &l.bq);
            add_bias(&mut k, &l.bk);
            add_bias(&mut v, &l.bv);
            rope(&mut q, hd, pos, &self.inv_freq);
            rope(&mut k, hd, pos, &self.inv_freq);
            self.k_cache[li][pos * kvd..(pos + 1) * kvd].copy_from_slice(&k);
            self.v_cache[li][pos * kvd..(pos + 1) * kvd].copy_from_slice(&v);

            let (kc, vc) = (&self.k_cache[li], &self.v_cache[li]);
            att.par_chunks_mut(hd).enumerate().for_each(|(head, out)| {
                let kvh = head / group;
                let qh = &q[head * hd..(head + 1) * hd];
                let mut scores: Vec<f32> = (0..=pos)
                    .map(|t| {
                        let kt = &kc[t * kvd + kvh * hd..t * kvd + (kvh + 1) * hd];
                        qh.iter().zip(kt).map(|(a, b)| a * b).sum::<f32>() * scale
                    })
                    .collect();
                let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0;
                for s in scores.iter_mut() {
                    *s = (*s - m).exp();
                    sum += *s;
                }
                out.fill(0.0);
                for (t, s) in scores.iter().enumerate() {
                    let w = s / sum;
                    let vt = &vc[t * kvd + kvh * hd..t * kvd + (kvh + 1) * hd];
                    for (o, &vv) in out.iter_mut().zip(vt) {
                        *o += w * vv;
                    }
                }
            });
            l.wo.matvec(&att, None, &mut tmp);
            for (a, b) in x.iter_mut().zip(&tmp) {
                *a += b;
            }

            // --- SwiGLU MLP ---
            rmsnorm(&x, &l.mlp_norm, c.eps, &mut h);
            let hq = QVec::from(&h);
            l.w_gate.matvec(&h, Some(&hq), &mut g);
            l.w_up.matvec(&h, Some(&hq), &mut u);
            for (gg, uu) in g.iter_mut().zip(&u) {
                *gg = *gg / (1.0 + (-*gg).exp()) * uu;
            }
            l.w_down.matvec(&g, None, &mut tmp);
            for (a, b) in x.iter_mut().zip(&tmp) {
                *a += b;
            }
        }
        rmsnorm(&x.clone(), &self.norm, c.eps, &mut x);
        let head = self.lm_head.as_ref().unwrap_or(&self.embed);
        let mut logits = vec![0f32; head.rows()];
        head.matvec(&x, None, &mut logits);
        logits
    }
}
