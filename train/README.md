# Training

Single-GPU training loop for the V1 transformer on `wikitext-2` via 🤗
`datasets` and the GPT-2 tokenizer from 🤗 `transformers`.

## Layout

| File | What it contains |
| --- | --- |
| `dataset.py` | `PackedTextDataset` — downloads wikitext-2, tokenizes, and packs into fixed-length chunks. |
| `trainer.py` | `train()` — AdamW + warmup/cosine LR + grad clipping + AMP + checkpointing. |
| `train.py` | Argparse entry point that wires the dataset → model → trainer. |

## Run locally

```bash
pip install -r requirements.txt
python -m train.train --num-steps 200 --batch-size 8 --seq-len 256
```

## Run on cw-dfw (single GPU) via cog

```bash
cog submit \
  --repo /Users/shanmugamr/learning \
  --cluster-name cw-dfw \
  --run-name transformer-v1-train \
  --command 'pip install -r requirements.txt && python -m train.train --num-steps 1000 --batch-size 16' \
  --gpus 1 \
  --time 01:00:00 \
  --partition interactive
```

Checkpoints land in `./checkpoints/` under the cog run root.
