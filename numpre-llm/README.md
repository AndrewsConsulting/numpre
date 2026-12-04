# numpre-llm — LLM inference from scratch in Rust

Runs Hugging Face checkpoints of the **Llama family** (Llama 3.x, SmolLM2,
TinyLlama, Qwen2/2.5) using only Rust you can read. There's no PyTorch, no
llama.cpp and no MLX. The only dependencies are `rayon` (threads), `memmap2`,
`serde_json` and `tokenizers`.

## What's inside (~700 lines)
| File | Role |
|---|---|
| `st.rs` | safetensors reader: memory-mapped files (including sharded checkpoints), BF16/F16/F32 conversion |
| `quant.rs` | int8 weights in groups of 32 with an f32 scale each (Q8_0 format); int8×int8 dot products that map to the ARM `sdot` instruction on M-series chips |
| `model.rs` | RMSNorm, RoPE (with Llama-3 scaling), grouped-query attention, SwiGLU, optional QKV bias (Qwen2), KV cache |
| `main.rs` | CLI, top-p sampling, chat templates (ChatML / Llama 3), streaming output, speed stats |

## Verified
`tests/reference.py` builds tiny random models in two styles and compares
every position's logits with an independent NumPy implementation of the
Hugging Face numerics:
- **Llama-3 style:** grouped-query attention, tied embeddings, Llama-3 RoPE scaling.
- **Qwen2 style:** QKV bias, untied LM head, BF16 weights.

| Mode | Max relative error | Correlation |
|---|---|---|
| f32 | ~1e-6 (exact up to float rounding) | 1.00000 |
| int8 | 2–4% | > 0.9994 |

## Run on a Mac (M4 / M5)
```bash
# 1. a model (any of these work)
pip install -U huggingface_hub
hf download HuggingFaceTB/SmolLM2-1.7B-Instruct --local-dir models/smollm2-1.7b
#   or Qwen/Qwen2.5-0.5B-Instruct, or meta-llama/Llama-3.2-1B-Instruct (needs licence acceptance on HF)

# 2. build (target-cpu=native is set in .cargo/config.toml)
cargo build --release -p numpre-llm

# 3. chat
./target/release/numpre-llm models/smollm2-1.7b --chat --prompt "Explain unified memory in 3 bullets" --max-tokens 200 --temp 0.7 --ctx 2048
```
Flags: `--f32` (exact, 4× more memory), `--ctx N` (KV-cache length), `--temp 0` (greedy), `--top-p`, `--seed`.

It prints speed (tokens/s) and memory use, so you can measure your own machine.

## Limits (honest)
- Runs on the CPU only (NEON SIMD + all cores). On Apple Silicon the GPU has more memory bandwidth, so MLX / llama.cpp-Metal will still be faster.
- The prompt is processed one token at a time (no batched prefill yet).
- Supports the Llama-family architecture only (no mixture-of-experts, no sliding-window attention).

## Next steps
1. Metal backend through `objc2-metal`: weights already sit in unified memory, so the GPU can read them with no copy.
2. Batched prefill (matrix × matrix) for fast prompt processing.
3. 4-bit weights (Q4) to halve memory traffic again.
4. int8 KV cache for long contexts.
