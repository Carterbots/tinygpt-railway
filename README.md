# TinyGPT on a free Railway VM

[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE)

A 1.82M-parameter character-level GPT trained from scratch in 26 minutes
on a free, no-signup Railway VM (`ssh railway.new`, 2 vCPU / 2 GB, no GPU).

## Model

- Architecture: 4 layers, 4 heads, 192 embedding dim, block size 128, batch 32
- Corpus: [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)
  (1,115,394 characters, vocab 65)
- Training: PyTorch CPU, AdamW, cosine LR 3e-3 → 3e-4, wall-clock budgeted
- Result: 707 steps, ~2.90M tokens at ~1,855 tok/s,
  validation loss **3.94 → 1.969**

## Model download

The trained checkpoint `model.pt` (7.3 MB) is attached to the
[Releases](https://github.com/Carterbots/tinygpt-railway/releases) page
(SHA-256 `33b80a7214e7bfda485af9af549363168b274a7d27895d7e5bb23bea9471605b`).
Load it with `torch.load("model.pt", weights_only=True)`.
Training log, summary and generated sample are in this repo
(`log.jsonl`, `summary.json`, `sample.txt`).

## Sample

Prompt `ROMEO:` — format learned, words still pseudo-English:

```
ROMEO:
But bead you wor you but rell to love with lovend.

PROMEENIO:
Narry tell onbour revereath my come.

DUKE VINCENTE:
That han the hemswas sir' prie stroust wich is in'd the I his mousin to me,
Sit sday be besticest man wear trus they seat som himbess:
```

## Run it yourself

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch
python3 train_tinygpt.py --deadline 2030-01-01T00:00:00Z --max-minutes 26
```

The script downloads the corpus, trains until the wall-clock budget ends,
checkpoints every 5 minutes, and writes `out/model.pt`, `out/log.jsonl`,
`out/sample.txt` and `out/summary.json`. Load the checkpoint with
`torch.load(..., weights_only=True)`.

Trained 2026-12-29 on a throwaway Railway free VM (Ubuntu 26.04, AMD EPYC,
~23% hypervisor CPU steal during training).

## License

[MITNC-1.1](LICENSE) (MIT + No Capture) — see
[the-shop/mitnc](https://github.com/the-shop/mitnc). Source-available,
not OSI Open Source.
