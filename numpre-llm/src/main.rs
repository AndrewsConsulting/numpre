//! numpre-llm — run a Hugging Face Llama/Qwen2/SmolLM2 checkpoint with
//! a from-scratch Rust engine (no ML framework).
//!
//!   numpre-llm <model_dir> --prompt "Explain RoPE" [--chat] [--max-tokens 256]
//!             [--temp 0.7] [--top-p 0.9] [--seed 42] [--ctx 4096] [--f32]
//!
//! <model_dir> holds config.json, tokenizer.json and *.safetensors.

mod model;
mod quant;
mod st;

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use model::Model;
use tokenizers::Tokenizer;

struct Args {
    dir: PathBuf,
    prompt: String,
    chat: bool,
    max_tokens: usize,
    temp: f32,
    top_p: f32,
    seed: u64,
    ctx: usize,
    f32: bool,
    token_ids: Option<Vec<usize>>, // test mode: run raw ids, dump logits
    dump: Option<PathBuf>,
}

fn parse_args() -> Result<Args, String> {
    let mut it = std::env::args().skip(1);
    let mut a = Args {
        dir: PathBuf::new(),
        prompt: "Hello".into(),
        chat: false,
        max_tokens: 128,
        temp: 0.0,
        top_p: 0.9,
        seed: 42,
        ctx: 4096,
        f32: false,
        token_ids: None,
        dump: None,
    };
    let mut dir = None;
    while let Some(arg) = it.next() {
        let mut val = |n: &str| it.next().ok_or(format!("{n} needs a value"));
        match arg.as_str() {
            "--prompt" => a.prompt = val("--prompt")?,
            "--chat" => a.chat = true,
            "--max-tokens" => a.max_tokens = val("--max-tokens")?.parse().map_err(|e| format!("{e}"))?,
            "--temp" => a.temp = val("--temp")?.parse().map_err(|e| format!("{e}"))?,
            "--top-p" => a.top_p = val("--top-p")?.parse().map_err(|e| format!("{e}"))?,
            "--seed" => a.seed = val("--seed")?.parse().map_err(|e| format!("{e}"))?,
            "--ctx" => a.ctx = val("--ctx")?.parse().map_err(|e| format!("{e}"))?,
            "--f32" => a.f32 = true,
            "--token-ids" => {
                a.token_ids = Some(val("--token-ids")?.split(',').map(|s| s.trim().parse().unwrap()).collect())
            }
            "--dump-logits" => a.dump = Some(val("--dump-logits")?.into()),
            "-h" | "--help" => return Err(String::new()),
            s if s.starts_with("--") => return Err(format!("unknown flag {s}")),
            s => dir = Some(PathBuf::from(s)),
        }
    }
    a.dir = dir.ok_or("missing <model_dir>")?;
    Ok(a)
}

/// xorshift64* — tiny deterministic RNG for sampling.
struct Rng(u64);
impl Rng {
    fn f32(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f32) / (1u64 << 24) as f32
    }
}

fn sample(logits: &[f32], temp: f32, top_p: f32, rng: &mut Rng) -> usize {
    if temp <= 0.0 {
        return logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    }
    let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<(usize, f32)> = logits.iter().enumerate().map(|(i, &l)| (i, ((l - m) / temp).exp())).collect();
    let z: f32 = p.iter().map(|x| x.1).sum();
    p.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let (mut cum, mut cut) = (0.0, p.len());
    for (i, x) in p.iter().enumerate() {
        cum += x.1 / z;
        if cum >= top_p {
            cut = i + 1;
            break;
        }
    }
    let kept = &p[..cut];
    let zk: f32 = kept.iter().map(|x| x.1).sum();
    let mut r = rng.f32() * zk;
    for x in kept {
        r -= x.1;
        if r <= 0.0 {
            return x.0;
        }
    }
    kept[kept.len() - 1].0
}

/// Pick a chat format from the tokenizer's special tokens.
fn chat_prompt(tok: &Tokenizer, user: &str) -> (String, Vec<String>) {
    if tok.token_to_id("<|im_start|>").is_some() {
        // ChatML: SmolLM2, Qwen2/2.5
        (format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"), vec!["<|im_end|>".into()])
    } else if tok.token_to_id("<|start_header_id|>").is_some() {
        // Llama 3.x
        (
            format!("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"),
            vec!["<|eot_id|>".into(), "<|end_of_text|>".into()],
        )
    } else {
        (format!("User: {user}\nAssistant:"), vec![])
    }
}

fn run() -> Result<(), String> {
    let a = parse_args().map_err(|e| {
        if e.is_empty() {
            "usage: numpre-llm <model_dir> --prompt TEXT [--chat] [--max-tokens N] [--temp T] [--top-p P] [--seed S] [--ctx N] [--f32]".into()
        } else {
            e
        }
    })?;

    let t0 = Instant::now();
    let mut m = Model::load(&a.dir, !a.f32, a.ctx)?;
    let load_s = t0.elapsed().as_secs_f64();

    // Test mode: raw token ids in, all-position logits out (for reference checks).
    if let Some(ids) = &a.token_ids {
        let mut all = Vec::new();
        for (pos, &t) in ids.iter().enumerate() {
            all.extend(m.forward(t, pos));
        }
        let bytes: Vec<u8> = all.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(a.dump.as_ref().ok_or("--dump-logits required")?, bytes).map_err(|e| e.to_string())?;
        return Ok(());
    }

    let tok = Tokenizer::from_file(a.dir.join("tokenizer.json")).map_err(|e| format!("tokenizer.json: {e}"))?;
    let (text, stops) = if a.chat { chat_prompt(&tok, &a.prompt) } else { (a.prompt.clone(), vec![]) };
    let add_special = !a.chat; // chat templates already include BOS where needed
    let ids: Vec<usize> = tok.encode(text.as_str(), add_special).map_err(|e| e.to_string())?.get_ids().iter().map(|&i| i as usize).collect();
    let mut stop_ids: Vec<usize> = stops.iter().filter_map(|s| tok.token_to_id(s)).map(|i| i as usize).collect();
    if let Some(eos) = tok.token_to_id("</s>").or(tok.token_to_id("<|endoftext|>")) {
        stop_ids.push(eos as usize);
    }

    eprintln!(
        "[numpre-llm] {} layers, dim {}, {} heads ({} kv) | weights {:.2} GB ({}) | KV cache {:.2} GB | loaded in {:.1}s | {} threads",
        m.cfg.layers,
        m.cfg.dim,
        m.cfg.heads,
        m.cfg.kv_heads,
        m.weight_bytes() as f64 / 1e9,
        if a.f32 { "f32" } else { "int8" },
        m.kv_bytes() as f64 / 1e9,
        load_s,
        rayon::current_num_threads()
    );

    // Prefill (token by token; simple and correct).
    let t1 = Instant::now();
    let mut logits = Vec::new();
    for (pos, &t) in ids.iter().enumerate() {
        logits = m.forward(t, pos);
    }
    let prefill_s = t1.elapsed().as_secs_f64();

    print!("{}", if a.chat { "" } else { a.prompt.as_str() });
    let mut rng = Rng(a.seed.max(1));
    let mut out: Vec<u32> = Vec::new();
    let mut printed = 0usize;
    let t2 = Instant::now();
    let mut pos = ids.len();
    for _ in 0..a.max_tokens {
        let next = sample(&logits, a.temp, a.top_p, &mut rng);
        if stop_ids.contains(&next) || pos >= m.ctx {
            break;
        }
        out.push(next as u32);
        // Decode the whole tail and print only the new characters (handles multi-token UTF-8).
        let s = tok.decode(&out, true).map_err(|e| e.to_string())?;
        if s.len() > printed && s.is_char_boundary(printed) {
            print!("{}", &s[printed..]);
            std::io::stdout().flush().ok();
            printed = s.len();
        }
        logits = m.forward(next, pos);
        pos += 1;
    }
    let gen_s = t2.elapsed().as_secs_f64();
    println!();
    eprintln!(
        "[numpre-llm] prompt {} tok in {:.2}s ({:.1} tok/s) | generated {} tok in {:.2}s ({:.1} tok/s)",
        ids.len(),
        prefill_s,
        ids.len() as f64 / prefill_s.max(1e-9),
        out.len(),
        gen_s,
        out.len() as f64 / gen_s.max(1e-9)
    );
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
