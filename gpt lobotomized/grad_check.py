"""
Gradient check for TransformerLM backpropagation.

Builds a tiny multi-layer Transformer model and compares every parameter's
analytical gradient (computed via model.backward()) against central finite-difference
numerical gradients:

    num_grad = (L(w + eps) - L(w - eps)) / (2 * eps)

If all relative errors are below the tolerance, backprop is mathematically verified.
"""

from __future__ import annotations

import random
import sys
from typing import Tuple

from model import TransformerConfig, TransformerLM


def run_gradient_check(
    eps: float = 1e-5,
    rel_tol: float = 1e-5,
    abs_tol: float = 1e-6,
    verbose: bool = True,
) -> Tuple[bool, float]:
    from model import AdamW

    cfg = TransformerConfig(
        vocab_size=6,
        block_size=4,
        d_model=8,
        n_heads=2,
        n_layers=2,
        d_ff=16,
    )
    model = TransformerLM(cfg, seed=42)

    # Deterministic tiny batch (B=2, T=4) exercising all token & position slots
    rng = random.Random(123)
    X = [[rng.randrange(cfg.vocab_size) for _ in range(cfg.block_size)] for _ in range(2)]
    Y = [[rng.randrange(cfg.vocab_size) for _ in range(cfg.block_size)] for _ in range(2)]

    # Take a few warmup steps so biases (init=0) and Q/K/V weights have non-trivial scale
    opt = AdamW(model.parameters(), lr=0.05)
    for _ in range(5):
        model.zero_grad()
        model.forward(X, Y)
        model.backward()
        opt.step()

    # 1. Analytical gradients
    model.zero_grad()
    _, base_loss = model.forward(X, Y)
    model.backward()

    overall_max_rel = 0.0
    all_passed = True

    if verbose:
        print("=" * 72)
        print(
            f"GRADIENT CHECK (tiny test model: {model.num_parameters():,} params, "
            f"d_model={cfg.d_model}, layers={cfg.n_layers}, heads={cfg.n_heads})"
        )
        print(f"Base loss: {base_loss:.6f} | eps={eps:.0e} | rel_tol={rel_tol:.0e}")
        print("-" * 72)
        print(f"{'Parameter':<24} {'Shape':<12} {'Max Rel Err':<14} {'Max Abs Err':<14} {'Status'}")
        print("-" * 72)

    for param in model.parameters():
        p_max_rel = 0.0
        p_max_abs = 0.0

        if param.is_2d:
            for i in range(param.rows):
                for j in range(param.cols):
                    orig = param.data[i][j]
                    ana = param.grad[i][j]

                    param.data[i][j] = orig + eps
                    _, loss_plus = model.forward(X, Y)
                    param.data[i][j] = orig - eps
                    _, loss_minus = model.forward(X, Y)
                    param.data[i][j] = orig

                    assert loss_plus is not None and loss_minus is not None
                    num = (loss_plus - loss_minus) / (2.0 * eps)
                    abs_err = abs(ana - num)
                    denom = max(1e-8, abs(ana) + abs(num))
                    rel_err = abs_err / denom

                    if abs_err > p_max_abs:
                        p_max_abs = abs_err
                    if max(abs(ana), abs(num)) > 1e-6 and rel_err > p_max_rel:
                        p_max_rel = rel_err
        else:
            for i in range(param.rows):
                orig = param.data[i]
                ana = param.grad[i]

                param.data[i] = orig + eps
                _, loss_plus = model.forward(X, Y)
                param.data[i] = orig - eps
                _, loss_minus = model.forward(X, Y)
                param.data[i] = orig

                assert loss_plus is not None and loss_minus is not None
                num = (loss_plus - loss_minus) / (2.0 * eps)
                abs_err = abs(ana - num)
                denom = max(1e-8, abs(ana) + abs(num))
                rel_err = abs_err / denom

                if abs_err > p_max_abs:
                    p_max_abs = abs_err
                if max(abs(ana), abs(num)) > 1e-6 and rel_err > p_max_rel:
                    p_max_rel = rel_err

        passed = (p_max_rel <= rel_tol) and (p_max_abs <= 1e-6)
        if not passed:
            all_passed = False
        if p_max_rel > overall_max_rel:
            overall_max_rel = p_max_rel

        if verbose:
            shape_str = f"({param.rows}, {param.cols})" if param.is_2d else f"({param.rows},)"
            status = "PASS" if passed else "FAIL"
            print(
                f"{param.name:<28} {shape_str:<10} {p_max_rel:<13.3e} {p_max_abs:<13.3e} {status}"
            )

    if verbose:
        print("=" * 72)
        if all_passed:
            print(
                f"[PASS] Gradient check PASSED across all {model.num_parameters():,} parameters! "
                f"Max relative error: {overall_max_rel:.3e} (< {rel_tol:.0e}). Backprop is correct."
            )
        else:
            print(
                f"[FAIL] Gradient check FAILED! Max relative error: {overall_max_rel:.3e}."
            )
        print("=" * 72)

    return all_passed, overall_max_rel


if __name__ == "__main__":
    ok, _ = run_gradient_check()
    sys.exit(0 if ok else 1)