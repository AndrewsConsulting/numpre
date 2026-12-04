# Train your own model from scratch

Everything here starts from **random weights**: your tokenizer, your data,
your training run. The result is a standard Llama-architecture checkpoint
that `numpre-llm` (Rust) runs directly.

```
your text ──prepare.py──► tokenizer.json + train.bin ──train.py──► model.safetensors ──numpre-llm──► text
```

## 1. Setup (Mac)
```bash
pip3 install torch tokenizers safetensors numpy
```
Training uses the Apple GPU automatically (PyTorch's MPS backend).

## 2. Get data
Any plain text works. Separate documents with a blank line.
For a first model, **TinyStories** works well: simple English stories that
small models can learn to write fluently.
```bash
hf download roneneldan/TinyStories TinyStoriesV2-GPT4-train.txt --repo-type dataset --local-dir data
```
Or use your own text, e.g. IT-support notes, a domain glossary or your papers.

## 3. Tokenizer + dataset
```bash
python3 trainer/prepare.py data/TinyStoriesV2-GPT4-train.txt --out runs/mymodel --vocab 8192 --max-mb 300
```

## 4. Train
```bash
python3 trainer/train.py --data runs/mymodel --steps 20000
```
- The default is about 16M parameters (dim 384, 8 layers, 6 heads / 2 KV heads, context 512). It's sized for a MacBook Air M4.
- The best checkpoint is saved to `runs/mymodel/` every 500 steps whenever validation loss improves.
- It prints elapsed time, so after the first evaluations you can estimate the total run time on your machine.
- A MacBook Air has no fan, so long runs slow down as it heats up. Keep it plugged in and on a hard surface.

## 5. Run it with your Rust engine
```bash
cargo build --release -p numpre-llm
./target/release/numpre-llm runs/mymodel --prompt "Once upon a time" --max-tokens 200 --temp 0.8
```

## Verified (in CI-like test, tiny model on synthetic stories)
- Training loss fell from 6.13 to 0.31 within 400 CPU steps.
- numpre-llm logits match PyTorch's: max relative error 4.5e-7 (f32) / 4.0e-3 (int8), 100% top-1 agreement.

## Honest expectations
| Size | What it can do |
|---|---|
| 1–20M on TinyStories | Coherent short children's stories, simple grammar |
| 20–100M | Better stories and consistency; needs hours to days on an M4 |
| General chat / facts | Needs billions of parameters and trillions of tokens, far beyond a laptop |

This is a **base model**: it continues text and does not follow instructions.
To make it chat, the next step is supervised fine-tuning on question–answer
pairs using the `<|im_start|>` / `<|im_end|>` tokens already in the tokenizer.
