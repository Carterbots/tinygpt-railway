#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Train a tiny character-level GPT on Tiny Shakespeare, wall-clock budgeted.

Sized for a 2 vCPU / 2 GB CPU-only box: ~1.8M params, block 128, batch 32.
Stops by deadline (not step count) so it always finishes in time to
checkpoint, sample, and hand the artifacts back.
"""
import argparse
import json
import math
import os
import time
import urllib.request
from datetime import datetime, timezone

import torch
import torch.nn as nn
import torch.nn.functional as F

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
BLOCK = 128
BATCH = 32
N_LAYER, N_HEAD, N_EMBD = 4, 4, 192
DROPOUT = 0.1
MAX_LR, MIN_LR = 3e-3, 3e-4


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(N_EMBD)
        self.attn = nn.MultiheadAttention(N_EMBD, N_HEAD, dropout=DROPOUT, batch_first=True)
        self.ln2 = nn.LayerNorm(N_EMBD)
        self.mlp = nn.Sequential(
            nn.Linear(N_EMBD, 4 * N_EMBD), nn.GELU(),
            nn.Linear(4 * N_EMBD, N_EMBD), nn.Dropout(DROPOUT),
        )

    def forward(self, x):
        h = self.ln1(x)
        mask = torch.triu(torch.ones(x.size(1), x.size(1), dtype=torch.bool), diagonal=1)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + a
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.tok = nn.Embedding(vocab, N_EMBD)
        self.pos = nn.Embedding(BLOCK, N_EMBD)
        self.drop = nn.Dropout(DROPOUT)
        self.blocks = nn.Sequential(*[Block() for _ in range(N_LAYER)])
        self.ln = nn.LayerNorm(N_EMBD)
        self.head = nn.Linear(N_EMBD, vocab, bias=False)
        self.head.weight = self.tok.weight  # weight tying
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None):
        x = self.drop(self.tok(idx) + self.pos(torch.arange(idx.size(1))))
        logits = self.head(self.ln(self.blocks(x)))
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, n, temperature=0.8, top_k=40):
        self.eval()
        for _ in range(n):
            logits, _ = self(idx[:, -BLOCK:])
            logits = logits[:, -1, :] / temperature
            vals, _ = torch.topk(logits, top_k)
            logits[logits < vals[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            idx = torch.cat([idx, nxt], dim=1)
        self.train()
        return idx


def get_batch(data):
    ix = torch.randint(len(data) - BLOCK - 1, (BATCH,))
    x = torch.stack([data[i:i + BLOCK] for i in ix])
    y = torch.stack([data[i + 1:i + BLOCK + 1] for i in ix])
    return x, y


@torch.no_grad()
def eval_loss(model, data, batches=20):
    model.eval()
    losses = [model(*get_batch(data))[1].item() for _ in range(batches)]
    model.train()
    return sum(losses) / len(losses)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deadline", required=True, help="ISO UTC, e.g. 2026-12-29T15:02:00Z")
    ap.add_argument("--max-minutes", type=float, default=26)
    args = ap.parse_args()
    deadline = datetime.fromisoformat(args.deadline.replace("Z", "+00:00")).timestamp()

    torch.manual_seed(1337)
    torch.set_num_threads(2)
    os.makedirs(OUT, exist_ok=True)

    data_path = os.path.join(OUT, "tinyshakespeare.txt")
    if not os.path.exists(data_path):
        print("downloading Tiny Shakespeare ...", flush=True)
        urllib.request.urlretrieve(DATA_URL, data_path)
    text = open(data_path, encoding="utf-8").read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]
    print(f"corpus {len(text)} chars, vocab {len(chars)}, train {len(train_data)}, val {len(val_data)}", flush=True)
    print(f"torch {torch.__version__}, threads {torch.get_num_threads()}", flush=True)

    model = TinyGPT(len(chars))
    params = sum(p.numel() for p in model.parameters())
    print(f"model params {params/1e6:.2f}M  layers={N_LAYER} heads={N_HEAD} embd={N_EMBD} block={BLOCK} batch={BATCH}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=MAX_LR, weight_decay=0.01, betas=(0.9, 0.95))

    start = time.time()
    budget = min(args.max_minutes * 60, deadline - start - 60)  # reserve 60s to save+sample
    if budget < 300:
        raise SystemExit(f"only {budget:.0f}s of training budget left, aborting")
    print(f"training budget {budget/60:.1f} min, deadline {args.deadline}", flush=True)

    log_path = os.path.join(OUT, "log.jsonl")
    step, tokens, loss_acc, loss_n, last_ckpt, last_log = 0, 0, 0.0, 0, start, start
    best_val = float("inf")
    history = []

    def save(tag, val):
        torch.save({
            "model": model.state_dict(), "chars": chars, "step": step,
            "val_loss": val, "params": params,
            "config": {"n_layer": N_LAYER, "n_head": N_HEAD, "n_embd": N_EMBD, "block": BLOCK},
        }, os.path.join(OUT, "model.pt"))
        print(f"[{tag}] checkpoint saved step={step} val={val:.4f}", flush=True)

    while True:
        elapsed = time.time() - start
        if elapsed >= budget:
            break
        progress = elapsed / budget
        if step < 30:
            lr = MAX_LR * (step + 1) / 30
        else:
            lr = MIN_LR + 0.5 * (MAX_LR - MIN_LR) * (1 + math.cos(math.pi * progress))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = get_batch(train_data)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        tokens += BATCH * BLOCK
        loss_acc += loss.item(); loss_n += 1

        now = time.time()
        if now - last_log >= 30 or step == 1:
            val = eval_loss(model, val_data)
            best_val = min(best_val, val)
            rec = {"step": step, "elapsed_s": round(elapsed), "train_loss": round(loss_acc / loss_n, 4),
                   "val_loss": round(val, 4), "lr": round(lr, 6), "tokens": tokens,
                   "tok_per_s": round(tokens / max(elapsed, 1))}
            history.append(rec)
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"step {step:5d}  {elapsed/60:5.1f}min  train {rec['train_loss']:.4f}  val {val:.4f}  "
                  f"lr {lr:.2e}  {rec['tok_per_s']} tok/s", flush=True)
            loss_acc, loss_n, last_log = 0.0, 0, now
        if now - last_ckpt >= 300:
            save("periodic", best_val)
            last_ckpt = now

    elapsed = time.time() - start
    final_val = eval_loss(model, val_data, batches=40)
    save("final", final_val)

    samples = []
    for prompt in ["ROMEO:\n", "To be, or not to be"]:
        idx = torch.tensor([[stoi[c] for c in prompt]], dtype=torch.long)
        out = model.generate(idx, 700)[0].tolist()
        samples.append("".join(chars[i] for i in out))
    sample_text = "\n\n---\n\n".join(samples)
    open(os.path.join(OUT, "sample.txt"), "w", encoding="utf-8").write(sample_text)

    summary = {
        "params": params, "steps": step, "tokens_seen": tokens,
        "train_seconds": round(elapsed), "tok_per_s": round(tokens / elapsed),
        "final_val_loss": round(final_val, 4), "best_val_loss": round(best_val, 4),
        "vocab": len(chars), "corpus_chars": len(text),
        "config": {"n_layer": N_LAYER, "n_head": N_HEAD, "n_embd": N_EMBD, "block": BLOCK, "batch": BATCH},
        "history": history,
    }
    open(os.path.join(OUT, "summary.json"), "w").write(json.dumps(summary, indent=2))
    print("===SUMMARY===")
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))
    print("===SAMPLE===")
    print(sample_text[:1500])
    print("===FILES===")
    for f in sorted(os.listdir(OUT)):
        print(f, os.path.getsize(os.path.join(OUT, f)))


if __name__ == "__main__":
    main()
