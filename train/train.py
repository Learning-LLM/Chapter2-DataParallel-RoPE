"""Single-GPU training entry point.

Run from the repository root:
    python -m train.train --num-steps 1000 --batch-size 8
"""

from __future__ import annotations

import argparse

import torch

from model.config import TransformerConfig
from model.transformer import Transformer

from .dataset import DatasetArgs, PackedTextDataset
from .trainer import TrainArgs, train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset-name", default="wikitext")
    parser.add_argument("--dataset-config", default="wikitext-2-raw-v1")
    parser.add_argument("--tokenizer-name", default="gpt2")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--seq-len", type=int, default=256)

    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)

    parser.add_argument("--num-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--output-dir", default="checkpoints")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision.")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    data_args = DatasetArgs(
        dataset_name=args.dataset_name,
        dataset_config=args.dataset_config,
        tokenizer_name=args.tokenizer_name,
        cache_dir=args.cache_dir,
        seq_len=args.seq_len,
    )
    dataset = PackedTextDataset(data_args)
    print(
        f"Dataset: {len(dataset):,} packed sequences "
        f"of length {args.seq_len} (vocab={dataset.vocab_size})",
        flush=True,
    )

    config = TransformerConfig(
        vocab_size=dataset.vocab_size,
        max_seq_len=args.seq_len,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
        pad_token_id=dataset.pad_token_id,
    )
    model = Transformer(config)
    print(f"Model parameters: {model.num_parameters():,}", flush=True)

    train_args = TrainArgs(
        output_dir=args.output_dir,
        num_steps=args.num_steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        log_every=args.log_every,
        save_every=args.save_every,
        seed=args.seed,
        use_amp=not args.no_amp,
    )

    train(model, dataset, train_args, device)


if __name__ == "__main__":
    main()
