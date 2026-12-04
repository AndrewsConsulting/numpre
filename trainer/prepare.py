"""Step 1 — build YOUR tokenizer and tokenise your corpus.

    python3 trainer/prepare.py data/*.txt --out runs/mymodel --vocab 8192

Writes:
    runs/mymodel/tokenizer.json   byte-level BPE trained on your text (HF format,
                                  loadable by numpre-llm's Rust `tokenizers`)
    runs/mymodel/train.bin        uint16 token ids (99%)
    runs/mymodel/val.bin          uint16 token ids (1%)
Documents are separated by blank lines (or one doc per file) and joined
with the <|endoftext|> token.
"""
import argparse
import os

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]


def iter_docs(paths, max_bytes):
    seen = 0
    for p in paths:
        with open(p, encoding="utf-8", errors="ignore") as f:
            text = f.read()
        for doc in text.split("\n\n"):
            doc = doc.strip()
            if doc:
                seen += len(doc)
                yield doc
                if max_bytes and seen >= max_bytes:
                    return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--max-mb", type=float, default=0, help="cap corpus size (0 = all)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cap = int(a.max_mb * 1e6)

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=a.vocab, special_tokens=SPECIALS, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=True
    )
    tok.train_from_iterator(iter_docs(a.files, cap), trainer=trainer)
    tok.save(os.path.join(a.out, "tokenizer.json"))
    eot = tok.token_to_id("<|endoftext|>")
    print(f"tokenizer: {tok.get_vocab_size()} tokens -> {a.out}/tokenizer.json")

    ids = []
    batch = []
    for doc in iter_docs(a.files, cap):
        batch.append(doc)
        if len(batch) == 1000:
            for e in tok.encode_batch(batch):
                ids.extend(e.ids + [eot])
            batch = []
    for e in tok.encode_batch(batch):
        ids.extend(e.ids + [eot])
    arr = np.array(ids, dtype=np.uint16)
    n_val = max(len(arr) // 100, 1)
    arr[:-n_val].tofile(os.path.join(a.out, "train.bin"))
    arr[-n_val:].tofile(os.path.join(a.out, "val.bin"))
    print(f"tokens: {len(arr):,} (train {len(arr) - n_val:,}, val {n_val:,})")


if __name__ == "__main__":
    main()
