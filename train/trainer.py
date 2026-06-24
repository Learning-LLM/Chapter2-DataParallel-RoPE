"""Single-GPU training loop with AdamW, warmup + cosine decay, and grad clipping."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model.transformer import Transformer


@dataclass
class TrainArgs:
    output_dir: str = "checkpoints"
    num_steps: int = 1000
    batch_size: int = 8
    learning_rate: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    log_every: int = 20
    save_every: int = 500
    seed: int = 0
    use_amp: bool = True


def _lr_at(step: int, args: TrainArgs) -> float:
    if step < args.warmup_steps:
        return args.learning_rate * (step + 1) / max(1, args.warmup_steps)
    progress = (step - args.warmup_steps) / max(1, args.num_steps - args.warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    min_lr = args.learning_rate * args.min_lr_ratio
    return min_lr + 0.5 * (args.learning_rate - min_lr) * (1.0 + math.cos(math.pi * progress))


def _set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def _build_optimizer(model: Transformer, args: TrainArgs) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(".bias"):
            no_decay.append(param)
        else:
            decay.append(param)
    groups = [
        {"params": decay, "weight_decay": args.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=args.learning_rate, betas=(args.beta1, args.beta2))


def train(
    model: Transformer,
    dataset: torch.utils.data.Dataset,
    args: TrainArgs,
    device: torch.device,
) -> None:
    torch.manual_seed(args.seed)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )

    model.to(device)
    model.train()

    optimizer = _build_optimizer(model, args)

    amp_enabled = args.use_amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_enabled and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and amp_dtype == torch.float16)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    step = 0
    t0 = time.time()
    running_loss = 0.0
    running_tokens = 0

    while step < args.num_steps:
        for input_ids, labels in loader:
            if step >= args.num_steps:
                break

            input_ids = input_ids.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            lr = _lr_at(step, args)
            _set_lr(optimizer, lr)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                logits = model(input_ids)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    labels.reshape(-1),
                )

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()

            running_loss += loss.item() * labels.numel()
            running_tokens += labels.numel()

            if (step + 1) % args.log_every == 0:
                avg_loss = running_loss / max(1, running_tokens)
                elapsed = time.time() - t0
                tok_per_sec = running_tokens / max(elapsed, 1e-6)
                print(
                    f"step {step + 1:>6d}/{args.num_steps} | "
                    f"loss {avg_loss:.4f} | "
                    f"ppl {math.exp(min(avg_loss, 20)):.2f} | "
                    f"lr {lr:.2e} | "
                    f"{tok_per_sec:,.0f} tok/s",
                    flush=True,
                )
                running_loss = 0.0
                running_tokens = 0
                t0 = time.time()

            if (step + 1) % args.save_every == 0:
                ckpt = output_dir / f"step_{step + 1}.pt"
                torch.save({"model": model.state_dict(), "step": step + 1}, ckpt)
                print(f"  saved checkpoint -> {ckpt}", flush=True)

            step += 1

    final = output_dir / "final.pt"
    torch.save({"model": model.state_dict(), "step": step}, final)
    print(f"training done; final checkpoint -> {final}", flush=True)
