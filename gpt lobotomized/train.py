"""
Train a ~200k-parameter character-level Transformer AI on input.txt.

Features:
- Runs a numerical vs. analytical gradient check on a tiny test model first.
- Builds a ~200k parameter Transformer language model matching input.txt's vocabulary.
- Splits input.txt 90% train / 10% validation.
- Prints train and validation loss every few hundred steps (default: every 200 steps).
- Generates sample text after training and saves checkpoint.json.
"""

from __future__ import annotations
testing = 150

import argparse
import math
import os
import random
import sys
import time
from typing import Dict, List, Tuple

from grad_check import run_gradient_check
from model import (
    AdamW,
    TransformerLM,
    build_200k_config,
    save_checkpoint,
)


def load_dataset(path: str) -> Tuple[List[int], List[int], Dict[str, int], Dict[int, str]]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find '{path}'. Place your training text in '{path}' and try again."
        )
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    if len(text) < 200:
        raise ValueError(f"'{path}' is too short ({len(text)} chars). Need at least 200 chars.")

    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    data = [stoi[ch] for ch in text]

    split = int(0.9 * len(data))
    train_data = data[:split]
    val_data = data[split:]
    return train_data, val_data, stoi, itos


def get_batch(
    data: List[int], batch_size: int, seq_len: int, rng: random.Random
) -> Tuple[List[List[int]], List[List[int]]]:
    max_start = len(data) - seq_len - 1
    if max_start <= 0:
        raise ValueError(
            f"Dataset split length ({len(data)}) must exceed seq_len + 1 ({seq_len + 1})."
        )
    xs: List[List[int]] = []
    ys: List[List[int]] = []
    for _ in range(batch_size):
        i = rng.randint(0, max_start)
        xs.append(data[i : i + seq_len])
        ys.append(data[i + 1 : i + 1 + seq_len])
    return xs, ys


def estimate_loss(
    model: TransformerLM,
    train_data: List[int],
    val_data: List[int],
    batch_size: int,
    seq_len: int,
    eval_iters: int,
    seed: int = 999,
) -> Tuple[float, float]:
    eval_rng = random.Random(seed)
    results = []
    for split_data in (train_data, val_data):
        total = 0.0
        for _ in range(eval_iters):
            xb, yb = get_batch(split_data, batch_size, seq_len, eval_rng)
            _, loss = model.forward(xb, yb)
            assert loss is not None
            total += loss
        results.append(total / eval_iters)
    return results[0], results[1]


def get_lr(step: int, max_steps: int, max_lr: float, min_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a ~200k-parameter Python AI on input.txt")
    parser.add_argument("--input", type=str, default="input.txt", help="Path to training text file")
    parser.add_argument("--steps", type=int, default = testing, help="Total training steps")
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=200,
        help="Print train & validation loss every N steps",
    )
    parser.add_argument("--eval-iters", type=int, default=8, help="Batches per loss evaluation")
    parser.add_argument("--batch-size", type=int, default=2, help="Sequences per training step")
    parser.add_argument("--seq-len", type=int, default=16, help="Context length per sequence (<= 32)")
    parser.add_argument("--lr", type=float, default=1.5e-3, help="Peak learning rate")
    parser.add_argument("--checkpoint", type=str, default="checkpoint.json", help="Checkpoint output")
    parser.add_argument("--generate-tokens", type=int, default=100, help="Sample tokens after training")
    parser.add_argument("--skip-grad-check", action="store_true", help="Skip startup gradient check")
    parser.add_argument("--seed", type=int, default=1337, help="Random seed")
    args = parser.parse_args()

    # 1. Numerical vs Analytical Gradient Check
    if not args.skip_grad_check:
        ok, _ = run_gradient_check(verbose=True)
        if not ok:
            print("Aborting training because gradient check failed.")
            sys.exit(1)

    # 2. Load input.txt
    train_data, val_data, stoi, itos = load_dataset(args.input)
    vocab_size = len(stoi)
    print(
        f"\nLoaded '{args.input}': {len(train_data) + len(val_data):,} chars "
        f"({len(train_data):,} train / {len(val_data):,} val) | vocab_size={vocab_size}"
    )

    # 3. Build ~200k parameter model
    cfg = build_200k_config(vocab_size=vocab_size, block_size=max(32, args.seq_len))
    model = TransformerLM(cfg, seed=args.seed)
    n_params = model.num_parameters()
    print(
        f"Initialized TransformerLM: {n_params:,} parameters "
        f"(d_model={cfg.d_model}, heads={cfg.n_heads}, layers={cfg.n_layers}, "
        f"d_ff={cfg.d_ff}, block_size={cfg.block_size})"
    )

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    train_rng = random.Random(args.seed + 1)
    warmup_steps = max(20, args.steps // 10)
    min_lr = args.lr * 0.1

    print(
        f"\nTraining for {args.steps} steps (batch_size={args.batch_size}, seq_len={args.seq_len}, "
        f"eval every {args.eval_interval} steps)...\n"
    )

    t0 = time.time()
    for step in range(args.steps + 1):
        if step % args.eval_interval == 0 or step == args.steps:
            train_loss, val_loss = estimate_loss(
                model,
                train_data,
                val_data,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                eval_iters=args.eval_iters,
            )
            cur_lr = get_lr(step, args.steps, args.lr, min_lr, warmup_steps)
            elapsed = time.time() - t0
            print(
                f"step {step:4d} / {args.steps} | "
                f"train loss: {train_loss:.4f} | val loss: {val_loss:.4f} | "
                f"lr: {cur_lr:.2e} | elapsed: {elapsed:6.1f}s",
                flush=True,
            )

        if step == args.steps:
            break

        xb, yb = get_batch(train_data, args.batch_size, args.seq_len, train_rng)
        model.zero_grad()
        _, _ = model.forward(xb, yb)
        model.backward()
        optimizer.clip_grad_norm(1.0)
        lr = get_lr(step, args.steps, args.lr, min_lr, warmup_steps)
        optimizer.step(lr=lr)

    save_checkpoint(args.checkpoint, model, stoi, itos)
    print(f"\nSaved checkpoint to '{args.checkpoint}'.")

    # 4. Generate a sample from the trained AI
    if args.generate_tokens > 0:
        prompt_ids = train_data[:1]
        generated_ids = model.generate(
            prompt_ids, max_new_tokens=args.generate_tokens, temperature=0.8, seed=args.seed
        )
        sample_text = "".join(itos[i] for i in generated_ids)
        print("\n--- Sample Generation ---")
        print(sample_text)
        print("-------------------------")


if __name__ == "__main__":
    main()