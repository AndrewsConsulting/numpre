"""Correctness check: tiny random models vs an independent NumPy implementation
of Hugging Face Llama/Qwen2 numerics.

    cargo build --release -p numpre-llm && python3 numpre-llm/tests/reference.py
"""
import json
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BIN = os.path.join(ROOT, "target", "release", "numpre-llm")


def write_safetensors(path, tensors, dtype):
    header, blobs, off = {}, [], 0
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype=np.float32)
        if dtype == "BF16":
            raw = (a.view(np.uint32) >> 16).astype(np.uint16).tobytes()  # truncation
        else:
            raw = a.tobytes()
        header[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    h = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def bf16_round(a):
    return ((a.astype(np.float32).view(np.uint32) >> 16) << 16).view(np.float32)


def inv_freq(cfg):
    hd = cfg["head_dim"]
    f = 1.0 / cfg["rope_theta"] ** (np.arange(0, hd, 2, dtype=np.float64) / hd)
    rs = cfg.get("rope_scaling")
    if rs:
        factor, low, high, old = rs["factor"], rs["low_freq_factor"], rs["high_freq_factor"], rs["original_max_position_embeddings"]
        wl = 2 * np.pi / f
        smooth = (old / wl - low) / (high - low)
        f = np.where(wl < old / high, f, np.where(wl > old / low, f / factor, (1 - smooth) * f / factor + smooth * f))
    return f


def reference(cfg, W, ids):
    D, nh, nkv, hd, L = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["num_hidden_layers"]
    T = len(ids)
    x = W["model.embed_tokens.weight"][ids].astype(np.float64)
    freqs = np.outer(np.arange(T), inv_freq(cfg))
    cos, sin = np.cos(np.concatenate([freqs, freqs], -1)), np.sin(np.concatenate([freqs, freqs], -1))

    def rms(v, w):
        return v / np.sqrt((v * v).mean(-1, keepdims=True) + cfg["rms_norm_eps"]) * w

    def rot(v):  # v: (T, H, hd)
        h = hd // 2
        rh = np.concatenate([-v[..., h:], v[..., :h]], -1)
        return v * cos[:, None, :] + rh * sin[:, None, :]

    mask = np.triu(np.full((T, T), -np.inf), 1)
    for i in range(L):
        p = f"model.layers.{i}."
        h = rms(x, W[p + "input_layernorm.weight"])
        q = h @ W[p + "self_attn.q_proj.weight"].T + W.get(p + "self_attn.q_proj.bias", 0)
        k = h @ W[p + "self_attn.k_proj.weight"].T + W.get(p + "self_attn.k_proj.bias", 0)
        v = h @ W[p + "self_attn.v_proj.weight"].T + W.get(p + "self_attn.v_proj.bias", 0)
        q, k, v = rot(q.reshape(T, nh, hd)), rot(k.reshape(T, nkv, hd)), v.reshape(T, nkv, hd)
        rep = nh // nkv
        k, v = np.repeat(k, rep, 1), np.repeat(v, rep, 1)
        s = np.einsum("thd,shd->hts", q, k) / np.sqrt(hd) + mask
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        o = np.einsum("hts,shd->thd", s, v).reshape(T, nh * hd)
        x = x + o @ W[p + "self_attn.o_proj.weight"].T
        h = rms(x, W[p + "post_attention_layernorm.weight"])
        g = h @ W[p + "mlp.gate_proj.weight"].T
        u = h @ W[p + "mlp.up_proj.weight"].T
        x = x + (g / (1 + np.exp(-g)) * u) @ W[p + "mlp.down_proj.weight"].T
    x = rms(x, W["model.norm.weight"])
    head = W["model.embed_tokens.weight"] if cfg["tie_word_embeddings"] else W["lm_head.weight"]
    return x @ head.T


def make(cfg, bias, dtype, seed):
    r = np.random.default_rng(seed)
    D, F, V = cfg["hidden_size"], cfg["intermediate_size"], cfg["vocab_size"]
    nh, nkv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    n = lambda *s: (r.standard_normal(s) * 0.08).astype(np.float32)
    W = {"model.embed_tokens.weight": n(V, D), "model.norm.weight": 1 + n(D)}
    if not cfg["tie_word_embeddings"]:
        W["lm_head.weight"] = n(V, D)
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}."
        W.update({
            p + "input_layernorm.weight": 1 + n(D),
            p + "post_attention_layernorm.weight": 1 + n(D),
            p + "self_attn.q_proj.weight": n(nh * hd, D),
            p + "self_attn.k_proj.weight": n(nkv * hd, D),
            p + "self_attn.v_proj.weight": n(nkv * hd, D),
            p + "self_attn.o_proj.weight": n(D, nh * hd),
            p + "mlp.gate_proj.weight": n(F, D),
            p + "mlp.up_proj.weight": n(F, D),
            p + "mlp.down_proj.weight": n(D, F),
        })
        if bias:
            W.update({p + "self_attn.q_proj.bias": n(nh * hd), p + "self_attn.k_proj.bias": n(nkv * hd), p + "self_attn.v_proj.bias": n(nkv * hd)})
    if dtype == "BF16":
        W = {k: bf16_round(v) for k, v in W.items()}
    return W


CASES = [
    ("llama3-style: GQA 8/2, tied, llama3 rope scaling, F32 file", False, "F32", {
        "hidden_size": 128, "intermediate_size": 320, "num_hidden_layers": 3, "num_attention_heads": 8,
        "num_key_value_heads": 2, "head_dim": 16, "vocab_size": 512, "rms_norm_eps": 1e-5, "rope_theta": 500000.0,
        "tie_word_embeddings": True, "max_position_embeddings": 4096, "hidden_act": "silu",
        "rope_scaling": {"rope_type": "llama3", "factor": 32.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                         "original_max_position_embeddings": 16}}),
    ("qwen2-style: QKV bias, untied head, MHA, BF16 file", True, "BF16", {
        "hidden_size": 96, "intermediate_size": 256, "num_hidden_layers": 2, "num_attention_heads": 6,
        "num_key_value_heads": 6, "head_dim": 16, "vocab_size": 300, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0,
        "tie_word_embeddings": False, "max_position_embeddings": 4096, "hidden_act": "silu"}),
]

ok = True
for name, bias, dtype, cfg in CASES:
    W = make(cfg, bias, dtype, seed=len(name))
    ids = list(np.random.default_rng(1).integers(0, cfg["vocab_size"], 24))
    ref = reference(cfg, W, ids)
    with tempfile.TemporaryDirectory() as d:
        json.dump(cfg, open(os.path.join(d, "config.json"), "w"))
        write_safetensors(os.path.join(d, "model.safetensors"), W, dtype)
        for mode in ("--f32", None):
            out = os.path.join(d, "logits.bin")
            cmd = [BIN, d, "--token-ids", ",".join(map(str, ids)), "--dump-logits", out] + ([mode] if mode else [])
            subprocess.run(cmd, check=True)
            got = np.fromfile(out, dtype=np.float32).reshape(len(ids), -1)
            err = np.abs(got - ref).max() / np.abs(ref).max()
            agree = (got.argmax(-1) == ref.argmax(-1)).mean()
            corr = np.corrcoef(got.ravel(), ref.ravel())[0, 1]
            label = "f32 " if mode else "int8"
            # int8: random tiny models have near-tied logits, so judge by error/correlation, not top-1
            passed = err < 1e-4 if mode else (corr > 0.995 and err < 0.05)
            ok &= passed
            print(f"{'PASS' if passed else 'FAIL'} [{label}] {name}: max rel err {err:.2e}, top-1 agreement {agree:.0%}, corr {corr:.5f}")
sys.exit(0 if ok else 1)
