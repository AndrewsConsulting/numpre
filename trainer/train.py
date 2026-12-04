"""Step 2 — train YOUR model from scratch (random init), Llama architecture.

    python3 trainer/train.py --data runs/mymodel --steps 20000

Runs on Apple GPU (MPS) automatically, else CUDA, else CPU. Every checkpoint
is a Hugging Face-compatible folder (config.json + model.safetensors +
tokenizer.json) that numpre-llm runs directly:

    ./target/release/numpre-llm runs/mymodel --prompt "Once upon a time" --temp 0.8

Default size (~16M params) is chosen for a MacBook Air M4; scale with
--dim/--layers once you see it working.
"""
import argparse
import json
import math
import os
import shutil
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file


class RMSNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def rope_cache(hd, T, theta, device):
    inv = 1.0 / theta ** (torch.arange(0, hd, 2, device=device).float() / hd)
    f = torch.outer(torch.arange(T, device=device).float(), inv)
    emb = torch.cat([f, f], -1)
    return emb.cos(), emb.sin()


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], -1)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        D, nh, nkv, hd, F_ = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"], c["intermediate_size"]
        self.nh, self.nkv, self.hd = nh, nkv, hd
        self.input_layernorm = RMSNorm(D, c["rms_norm_eps"])
        self.post_attention_layernorm = RMSNorm(D, c["rms_norm_eps"])
        self.q_proj = nn.Linear(D, nh * hd, bias=False)
        self.k_proj = nn.Linear(D, nkv * hd, bias=False)
        self.v_proj = nn.Linear(D, nkv * hd, bias=False)
        self.o_proj = nn.Linear(nh * hd, D, bias=False)
        self.gate_proj = nn.Linear(D, F_, bias=False)
        self.up_proj = nn.Linear(D, F_, bias=False)
        self.down_proj = nn.Linear(F_, D, bias=False)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        h = self.input_layernorm(x)
        q = self.q_proj(h).view(B, T, self.nh, self.hd).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.nkv, self.hd).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.nkv, self.hd).transpose(1, 2)
        q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
        rep = self.nh // self.nkv
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)  # head h uses kv head h // rep
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(a.transpose(1, 2).reshape(B, T, -1))
        h = self.post_attention_layernorm(x)
        return x + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))


class LM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.embed_tokens = nn.Embedding(c["vocab_size"], c["hidden_size"])
        self.layers = nn.ModuleList(Block(c) for _ in range(c["num_hidden_layers"]))
        self.norm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])
        self.apply(self._init)
        for b in self.layers:  # scaled init on residual projections (GPT-2 style)
            for w in (b.o_proj.weight, b.down_proj.weight):
                nn.init.normal_(w, std=0.02 / math.sqrt(2 * c["num_hidden_layers"]))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None):
        T = idx.shape[1]
        cos, sin = rope_cache(self.c["head_dim"], T, self.c["rope_theta"], idx.device)
        x = self.embed_tokens(idx)
        for b in self.layers:
            x = b(x, cos, sin)
        logits = self.norm(x) @ self.embed_tokens.weight.T  # tied head
        loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def hf_state_dict(self):
        """Tensor names exactly as Hugging Face LlamaForCausalLM uses them."""
        out = {"model.embed_tokens.weight": self.embed_tokens.weight, "model.norm.weight": self.norm.weight}
        for i, b in enumerate(self.layers):
            p = f"model.layers.{i}."
            out.update({
                p + "input_layernorm.weight": b.input_layernorm.weight,
                p + "post_attention_layernorm.weight": b.post_attention_layernorm.weight,
                p + "self_attn.q_proj.weight": b.q_proj.weight,
                p + "self_attn.k_proj.weight": b.k_proj.weight,
                p + "self_attn.v_proj.weight": b.v_proj.weight,
                p + "self_attn.o_proj.weight": b.o_proj.weight,
                p + "mlp.gate_proj.weight": b.gate_proj.weight,
                p + "mlp.up_proj.weight": b.up_proj.weight,
                p + "mlp.down_proj.weight": b.down_proj.weight,
            })
        return {k: v.detach().float().cpu().contiguous() for k, v in out.items()}


def save(model, out, data_dir, step, val_loss):
    os.makedirs(out, exist_ok=True)
    save_file(model.hf_state_dict(), os.path.join(out, "model.safetensors"), metadata={"step": str(step), "val_loss": f"{val_loss:.4f}"})
    cfg = dict(model.c, architectures=["LlamaForCausalLM"], model_type="llama", torch_dtype="float32")
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)
    src = os.path.join(data_dir, "tokenizer.json")
    if os.path.abspath(src) != os.path.abspath(os.path.join(out, "tokenizer.json")):
        shutil.copy(src, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder from prepare.py")
    ap.add_argument("--out", help="checkpoint folder (default: same as --data)")
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--ffn", type=int, default=1024)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    out = a.out or a.data
    torch.manual_seed(a.seed)
    dev = a.device if a.device != "auto" else ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

    with open(os.path.join(a.data, "tokenizer.json")) as f:
        tj = json.load(f)
    n_vocab = max([len(tj["model"]["vocab"])] + [t["id"] + 1 for t in tj.get("added_tokens", [])])
    n_vocab = (n_vocab + 63) // 64 * 64  # pad to a multiple of 64 (faster matmuls; also keeps cols%32==0)
    c = {
        "hidden_size": a.dim, "intermediate_size": a.ffn, "num_hidden_layers": a.layers,
        "num_attention_heads": a.heads, "num_key_value_heads": a.kv_heads, "head_dim": a.dim // a.heads,
        "vocab_size": n_vocab, "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "max_position_embeddings": a.ctx,
        "tie_word_embeddings": True, "hidden_act": "silu",
    }
    model = LM(c).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    train = np.memmap(os.path.join(a.data, "train.bin"), dtype=np.uint16, mode="r")
    val = np.memmap(os.path.join(a.data, "val.bin"), dtype=np.uint16, mode="r")
    tokens_per_step = a.batch * a.accum * a.ctx
    print(f"device {dev} | {n_params / 1e6:.1f}M params | train {len(train):,} tok | {tokens_per_step:,} tok/step | "
          f"{a.steps * tokens_per_step / max(len(train), 1):.2f} epochs")

    def get(split):
        d = train if split == "train" else val
        ix = np.random.randint(0, len(d) - a.ctx - 1, a.batch)
        x = torch.from_numpy(np.stack([d[i:i + a.ctx].astype(np.int64) for i in ix]))
        y = torch.from_numpy(np.stack([d[i + 1:i + 1 + a.ctx].astype(np.int64) for i in ix]))
        return x.to(dev), y.to(dev)

    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.95))

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        p = (s - a.warmup) / max(1, a.steps - a.warmup)
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    @torch.no_grad()
    def evaluate():
        model.eval()
        losses = [model(*get("val"))[1].item() for _ in range(20)]
        model.train()
        return float(np.mean(losses))

    best = float("inf")
    t0 = time.time()
    for step in range(a.steps + 1):
        if step % a.eval_every == 0 or step == a.steps:
            vl = evaluate()
            el = time.time() - t0
            print(f"step {step:6d} | val loss {vl:.3f} (ppl {math.exp(vl):.1f}) | {el / 60:.1f} min elapsed", flush=True)
            if vl < best:
                best = vl
                save(model, out, a.data, step, vl)
            if step == a.steps:
                break
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        for _ in range(a.accum):
            _, loss = model(*get("train"))
            (loss / a.accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 50 == 0:
            print(f"  step {step:6d} | train loss {loss.item():.3f} | lr {lr_at(step):.2e}", flush=True)
    print(f"done. best val loss {best:.3f} -> {out}/ (config.json, model.safetensors, tokenizer.json)")


if __name__ == "__main__":
    main()
