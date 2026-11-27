"""
Pure-Python ~200k-parameter Character-Level Transformer Language Model (GPT-style)
with explicit manual forward & backward passes (no autograd dependencies).
"""

from __future__ import annotations

import json
import math
import operator
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

_MUL = operator.mul
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_GELU_CONST = 0.044715


def _zeros_1d(n: int) -> List[float]:
    return [0.0] * n


def _zeros_2d(rows: int, cols: int) -> List[List[float]]:
    return [[0.0] * cols for _ in range(rows)]


def _ones_1d(n: int) -> List[float]:
    return [1.0] * n


def _randn_2d(rows: int, cols: int, std: float, rng: random.Random) -> List[List[float]]:
    return [[rng.gauss(0.0, std) for _ in range(cols)] for _ in range(rows)]


def _transpose(M: List[List[float]]) -> List[List[float]]:
    return [list(col) for col in zip(*M)]


def _matmul(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    """(M, K) @ (K, N) -> (M, N)"""
    BT = _transpose(B)
    return [[sum(map(_MUL, row, col)) for col in BT] for row in A]


def _matmul_nt(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    """(M, K) @ (N, K)^T -> (M, N) without extra transpose of B."""
    return [[sum(map(_MUL, row, col)) for col in B] for row in A]


def _matmul_tn(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    """(K, M)^T @ (K, N) -> (M, N)"""
    AT = _transpose(A)
    BT = _transpose(B)
    return [[sum(map(_MUL, row, col)) for col in BT] for row in AT]


@dataclass
class TransformerConfig:
    vocab_size: int = 65
    block_size: int = 32
    d_model: int = 88
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 352

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )


class Parameter:
    """Wraps a 1D or 2D parameter matrix alongside its accumulated gradient."""

    def __init__(self, name: str, data):
        self.name = name
        self.data = data  # List[float] or List[List[float]]
        self.is_2d = isinstance(data[0], list)
        if self.is_2d:
            self.rows = len(data)
            self.cols = len(data[0])
            self.grad = _zeros_2d(self.rows, self.cols)
        else:
            self.rows = len(data)
            self.cols = 1
            self.grad = _zeros_1d(self.rows)

    def numel(self) -> int:
        return self.rows * self.cols if self.is_2d else self.rows

    def zero_grad(self) -> None:
        if self.is_2d:
            for row in self.grad:
                for j in range(len(row)):
                    row[j] = 0.0
        else:
            for i in range(len(self.grad)):
                self.grad[i] = 0.0


class Linear:
    def __init__(
        self, name: str, in_features: int, out_features: int, std: float, rng: random.Random
    ):
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(f"{name}.weight", _randn_2d(in_features, out_features, std, rng))
        self.bias = Parameter(f"{name}.bias", _zeros_1d(out_features))
        self._x_cache: Optional[List[List[float]]] = None

    def parameters(self) -> List[Parameter]:
        return [self.weight, self.bias]

    def forward(self, x: List[List[float]]) -> List[List[float]]:
        self._x_cache = x
        W = self.weight.data
        b = self.bias.data
        WT = _transpose(W)
        out = []
        for row in x:
            out.append([sum(map(_MUL, row, w_col)) + b_j for w_col, b_j in zip(WT, b)])
        return out

    def backward(self, dout: List[List[float]]) -> List[List[float]]:
        x = self._x_cache
        assert x is not None
        W = self.weight.data
        dW = self.weight.grad
        db = self.bias.grad

        # db += sum over N of dout
        for row in dout:
            for j, v in enumerate(row):
                db[j] += v

        # dW += x^T @ dout (in-place accumulation without temporary matrix)
        xT = _transpose(x)
        doutT = _transpose(dout)
        for i in range(self.in_features):
            x_col = xT[i]
            dW_row = dW[i]
            for j in range(self.out_features):
                dW_row[j] += sum(map(_MUL, x_col, doutT[j]))

        # dx = dout @ W^T
        return _matmul_nt(dout, W)


class LayerNorm:
    def __init__(self, name: str, dim: int, eps: float = 1e-5):
        self.dim = dim
        self.eps = eps
        self.gamma = Parameter(f"{name}.gamma", _ones_1d(dim))
        self.beta = Parameter(f"{name}.beta", _zeros_1d(dim))
        self._cache: Optional[Tuple[List[List[float]], List[float]]] = None

    def parameters(self) -> List[Parameter]:
        return [self.gamma, self.beta]

    def forward(self, x: List[List[float]]) -> List[List[float]]:
        dim = self.dim
        eps = self.eps
        gamma = self.gamma.data
        beta = self.beta.data
        x_hat_all: List[List[float]] = []
        inv_stds: List[float] = []
        out: List[List[float]] = []

        for row in x:
            mu = sum(row) / dim
            xc = [v - mu for v in row]
            var = sum(v * v for v in xc) / dim
            inv_std = 1.0 / math.sqrt(var + eps)
            x_hat = [v * inv_std for v in xc]
            x_hat_all.append(x_hat)
            inv_stds.append(inv_std)
            out.append([g * xh + b for g, xh, b in zip(gamma, x_hat, beta)])

        self._cache = (x_hat_all, inv_stds)
        return out

    def backward(self, dout: List[List[float]]) -> List[List[float]]:
        assert self._cache is not None
        x_hat_all, inv_stds = self._cache
        dim = self.dim
        gamma = self.gamma.data
        dgamma = self.gamma.grad
        dbeta = self.beta.grad
        dx: List[List[float]] = []

        for dy, x_hat, inv_std in zip(dout, x_hat_all, inv_stds):
            for j in range(dim):
                dgamma[j] += dy[j] * x_hat[j]
                dbeta[j] += dy[j]

            dx_hat = [dy_j * g_j for dy_j, g_j in zip(dy, gamma)]
            sum_dxh = sum(dx_hat)
            sum_dxh_xh = sum(map(_MUL, dx_hat, x_hat))
            scale = inv_std / dim
            dx.append(
                [
                    scale * (dim * dxh_j - sum_dxh - xh_j * sum_dxh_xh)
                    for dxh_j, xh_j in zip(dx_hat, x_hat)
                ]
            )
        return dx


class CausalSelfAttention:
    def __init__(self, name: str, cfg: TransformerConfig, rng: random.Random):
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        init_std = 0.02
        proj_std = 0.02 / math.sqrt(2.0 * cfg.n_layers)
        self.c_attn = Linear(f"{name}.c_attn", cfg.d_model, 3 * cfg.d_model, init_std, rng)
        self.c_proj = Linear(f"{name}.c_proj", cfg.d_model, cfg.d_model, proj_std, rng)
        self._cache = None

    def parameters(self) -> List[Parameter]:
        return self.c_attn.parameters() + self.c_proj.parameters()

    def forward(self, x: List[List[float]], B: int, T: int) -> List[List[float]]:
        D = self.d_model
        H = self.n_heads
        Dh = self.head_dim
        scale = self.scale

        qkv = self.c_attn.forward(x)  # (B*T, 3*D)
        ctx_flat: List[List[float]] = [_zeros_1d(D) for _ in range(B * T)]
        # Store per-(b, h) Q, K, V, probs for exact backward
        attn_cache = []

        for b in range(B):
            base = b * T
            for h in range(H):
                h_start = h * Dh
                h_end = h_start + Dh

                Q_bh = [qkv[base + t][h_start:h_end] for t in range(T)]
                K_bh = [qkv[base + t][D + h_start : D + h_end] for t in range(T)]
                V_bh = [qkv[base + t][2 * D + h_start : 2 * D + h_end] for t in range(T)]

                probs_bh: List[List[float]] = []
                for t1 in range(T):
                    q_t1 = Q_bh[t1]
                    logits = [
                        scale * sum(map(_MUL, q_t1, K_bh[t2])) for t2 in range(t1 + 1)
                    ]
                    m = max(logits)
                    exps = [math.exp(v - m) for v in logits]
                    s = sum(exps)
                    p_row = [e / s for e in exps]
                    probs_bh.append(p_row)

                    # ctx[t1] = sum_{t2 <= t1} p_row[t2] * V[t2]
                    out_row = ctx_flat[base + t1]
                    for d in range(Dh):
                        val = 0.0
                        for t2 in range(t1 + 1):
                            val += p_row[t2] * V_bh[t2][d]
                        out_row[h_start + d] = val

                attn_cache.append((b, h, Q_bh, K_bh, V_bh, probs_bh))

        self._cache = (B, T, attn_cache)
        return self.c_proj.forward(ctx_flat)

    def backward(self, dout: List[List[float]]) -> List[List[float]]:
        assert self._cache is not None
        B, T, attn_cache = self._cache
        D = self.d_model
        Dh = self.head_dim
        scale = self.scale

        dctx = self.c_proj.backward(dout)
        dqkv = [_zeros_1d(3 * D) for _ in range(B * T)]

        for b, h, Q_bh, K_bh, V_bh, probs_bh in attn_cache:
            base = b * T
            h_start = h * Dh
            h_end = h_start + Dh
            dctx_bh = [dctx[base + t][h_start:h_end] for t in range(T)]

            dQ_bh = [_zeros_1d(Dh) for _ in range(T)]
            dK_bh = [_zeros_1d(Dh) for _ in range(T)]
            dV_bh = [_zeros_1d(Dh) for _ in range(T)]

            for t1 in range(T):
                p_row = probs_bh[t1]
                dctx_t1 = dctx_bh[t1]

                # dprobs[t1, t2] and accumulate dV[t2]
                dprobs_row = []
                for t2 in range(t1 + 1):
                    p = p_row[t2]
                    v_t2 = V_bh[t2]
                    dp = sum(map(_MUL, dctx_t1, v_t2))
                    dprobs_row.append(dp)
                    dv_t2 = dV_bh[t2]
                    for d in range(Dh):
                        dv_t2[d] += p * dctx_t1[d]

                # softmax backward
                dot = sum(map(_MUL, p_row, dprobs_row))
                dscores_row = [p * (dp - dot) for p, dp in zip(p_row, dprobs_row)]

                # Q and K grads
                dq_t1 = dQ_bh[t1]
                q_t1 = Q_bh[t1]
                for t2 in range(t1 + 1):
                    ds = scale * dscores_row[t2]
                    k_t2 = K_bh[t2]
                    dk_t2 = dK_bh[t2]
                    for d in range(Dh):
                        dq_t1[d] += ds * k_t2[d]
                        dk_t2[d] += ds * q_t1[d]

            for t in range(T):
                row = dqkv[base + t]
                row[h_start:h_end] = dQ_bh[t]
                row[D + h_start : D + h_end] = dK_bh[t]
                row[2 * D + h_start : 2 * D + h_end] = dV_bh[t]

        return self.c_attn.backward(dqkv)


class FeedForward:
    def __init__(self, name: str, cfg: TransformerConfig, rng: random.Random):
        init_std = 0.02
        proj_std = 0.02 / math.sqrt(2.0 * cfg.n_layers)
        self.fc1 = Linear(f"{name}.fc1", cfg.d_model, cfg.d_ff, init_std, rng)
        self.fc2 = Linear(f"{name}.fc2", cfg.d_ff, cfg.d_model, proj_std, rng)
        self._gelu_cache: Optional[Tuple[List[List[float]], List[List[float]]]] = None

    def parameters(self) -> List[Parameter]:
        return self.fc1.parameters() + self.fc2.parameters()

    def forward(self, x: List[List[float]]) -> List[List[float]]:
        h = self.fc1.forward(x)
        tanh_u_all: List[List[float]] = []
        act: List[List[float]] = []

        for row in h:
            t_row = []
            a_row = []
            for v in row:
                u = _SQRT_2_OVER_PI * (v + _GELU_CONST * v * v * v)
                t = math.tanh(u)
                t_row.append(t)
                a_row.append(0.5 * v * (1.0 + t))
            tanh_u_all.append(t_row)
            act.append(a_row)

        self._gelu_cache = (h, tanh_u_all)
        return self.fc2.forward(act)

    def backward(self, dout: List[List[float]]) -> List[List[float]]:
        assert self._gelu_cache is not None
        h, tanh_u_all = self._gelu_cache
        dact = self.fc2.backward(dout)

        dh: List[List[float]] = []
        for da_row, h_row, t_row in zip(dact, h, tanh_u_all):
            dh_row = []
            for da, v, t in zip(da_row, h_row, t_row):
                du_dx = _SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_CONST * v * v)
                dgelu = 0.5 * (1.0 + t) + 0.5 * v * (1.0 - t * t) * du_dx
                dh_row.append(da * dgelu)
            dh.append(dh_row)

        return self.fc1.backward(dh)


class TransformerBlock:
    def __init__(self, name: str, cfg: TransformerConfig, rng: random.Random):
        self.ln1 = LayerNorm(f"{name}.ln1", cfg.d_model)
        self.attn = CausalSelfAttention(f"{name}.attn", cfg, rng)
        self.ln2 = LayerNorm(f"{name}.ln2", cfg.d_model)
        self.mlp = FeedForward(f"{name}.mlp", cfg, rng)

    def parameters(self) -> List[Parameter]:
        return (
            self.ln1.parameters()
            + self.attn.parameters()
            + self.ln2.parameters()
            + self.mlp.parameters()
        )

    def forward(self, x: List[List[float]], B: int, T: int) -> List[List[float]]:
        a = self.attn.forward(self.ln1.forward(x), B, T)
        x1 = [[xv + av for xv, av in zip(xr, ar)] for xr, ar in zip(x, a)]
        m = self.mlp.forward(self.ln2.forward(x1))
        x2 = [[x1v + mv for x1v, mv in zip(x1r, mr)] for x1r, mr in zip(x1, m)]
        return x2

    def backward(self, dout: List[List[float]]) -> List[List[float]]:
        d_mlp_out = self.ln2.backward(self.mlp.backward(dout))
        dx1 = [[dv + dmv for dv, dmv in zip(dr, dmr)] for dr, dmr in zip(dout, d_mlp_out)]
        d_attn_out = self.ln1.backward(self.attn.backward(dx1))
        dx = [[dx1v + dav for dx1v, dav in zip(dx1r, dar)] for dx1r, dar in zip(dx1, d_attn_out)]
        return dx


class TransformerLM:
    """Decoder-only Character-Level Transformer Language Model."""

    def __init__(self, config: TransformerConfig, seed: int = 1337):
        self.config = config
        rng = random.Random(seed)

        self.wte = Parameter("wte", _randn_2d(config.vocab_size, config.d_model, 0.02, rng))
        self.wpe = Parameter("wpe", _randn_2d(config.block_size, config.d_model, 0.02, rng))
        self.blocks = [
            TransformerBlock(f"block_{i}", config, rng) for i in range(config.n_layers)
        ]
        self.ln_f = LayerNorm("ln_f", config.d_model)
        self.lm_head = Linear("lm_head", config.d_model, config.vocab_size, 0.02, rng)

        self._fwd_cache = None

    def parameters(self) -> List[Parameter]:
        params = [self.wte, self.wpe]
        for blk in self.blocks:
            params.extend(blk.parameters())
        params.extend(self.ln_f.parameters())
        params.extend(self.lm_head.parameters())
        return params

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    def forward(
        self, idx: List[List[int]], targets: Optional[List[List[int]]] = None
    ) -> Tuple[List[List[float]], Optional[float]]:
        B = len(idx)
        T = len(idx[0])
        if T > self.config.block_size:
            raise ValueError(f"Sequence length {T} exceeds block_size {self.config.block_size}")

        wte = self.wte.data
        wpe = self.wpe.data

        x: List[List[float]] = []
        for b in range(B):
            seq = idx[b]
            for t in range(T):
                tok_vec = wte[seq[t]]
                pos_vec = wpe[t]
                x.append([tv + pv for tv, pv in zip(tok_vec, pos_vec)])

        for blk in self.blocks:
            x = blk.forward(x, B, T)

        x = self.ln_f.forward(x)
        logits = self.lm_head.forward(x)  # (B*T, V)

        if targets is None:
            self._fwd_cache = None
            return logits, None

        flat_targets = [y for seq in targets for y in seq]
        N = len(flat_targets)
        probs: List[List[float]] = []
        total_nll = 0.0

        for row, y in zip(logits, flat_targets):
            m = max(row)
            exps = [math.exp(v - m) for v in row]
            s = sum(exps)
            p_row = [e / s for e in exps]
            probs.append(p_row)
            total_nll -= math.log(max(p_row[y], 1e-12))

        loss = total_nll / N
        self._fwd_cache = (idx, flat_targets, probs, B, T)
        return logits, loss

    def backward(self) -> None:
        if self._fwd_cache is None:
            raise RuntimeError("Must call forward(idx, targets) before backward().")

        idx, flat_targets, probs, B, T = self._fwd_cache
        N = len(flat_targets)
        inv_N = 1.0 / N

        dlogits: List[List[float]] = []
        for p_row, y in zip(probs, flat_targets):
            d_row = [p * inv_N for p in p_row]
            d_row[y] -= inv_N
            dlogits.append(d_row)

        dx = self.lm_head.backward(dlogits)
        dx = self.ln_f.backward(dx)

        for blk in reversed(self.blocks):
            dx = blk.backward(dx)

        dwte = self.wte.grad
        dwpe = self.wpe.grad
        D = self.config.d_model

        for b in range(B):
            base = b * T
            seq = idx[b]
            for t in range(T):
                dx_row = dx[base + t]
                wte_g = dwte[seq[t]]
                wpe_g = dwpe[t]
                for d in range(D):
                    g = dx_row[d]
                    wte_g[d] += g
                    wpe_g[d] += g

    def generate(
        self,
        prompt_ids: List[int],
        max_new_tokens: int,
        temperature: float = 0.85,
        seed: Optional[int] = None,
    ) -> List[int]:
        rng = random.Random(seed) if seed is not None else random
        ids = list(prompt_ids)
        for _ in range(max_new_tokens):
            ctx = ids[-self.config.block_size :]
            logits, _ = self.forward([ctx], targets=None)
            last_logits = logits[-1]
            if temperature <= 0.0:
                next_id = max(range(len(last_logits)), key=lambda i: last_logits[i])
            else:
                scaled = [v / temperature for v in last_logits]
                m = max(scaled)
                exps = [math.exp(v - m) for v in scaled]
                s = sum(exps)
                probs = [e / s for e in exps]
                r = rng.random()
                cdf = 0.0
                next_id = len(probs) - 1
                for i, p in enumerate(probs):
                    cdf += p
                    if r <= cdf:
                        next_id = i
                        break
            ids.append(next_id)
        return ids

    def state_dict(self) -> Dict[str, object]:
        return {
            "config": {
                "vocab_size": self.config.vocab_size,
                "block_size": self.config.block_size,
                "d_model": self.config.d_model,
                "n_heads": self.config.n_heads,
                "n_layers": self.config.n_layers,
                "d_ff": self.config.d_ff,
            },
            "params": {p.name: p.data for p in self.parameters()},
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        param_map: Dict[str, object] = state["params"]  # type: ignore[assignment]
        for p in self.parameters():
            loaded = param_map[p.name]
            if p.is_2d:
                for i in range(p.rows):
                    p.data[i][:] = loaded[i]  # type: ignore[index]
            else:
                p.data[:] = loaded  # type: ignore[index]


class AdamW:
    def __init__(
        self,
        params: List[Parameter],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        self.params = params
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.step_count = 0

        self.m = []
        self.v = []
        for p in params:
            if p.is_2d:
                self.m.append(_zeros_2d(p.rows, p.cols))
                self.v.append(_zeros_2d(p.rows, p.cols))
            else:
                self.m.append(_zeros_1d(p.rows))
                self.v.append(_zeros_1d(p.rows))

    def clip_grad_norm(self, max_norm: float) -> float:
        sq_sum = 0.0
        for p in self.params:
            if p.is_2d:
                for row in p.grad:
                    sq_sum += sum(g * g for g in row)
            else:
                sq_sum += sum(g * g for g in p.grad)
        norm = math.sqrt(sq_sum)
        if norm > max_norm and norm > 0.0:
            scale = max_norm / norm
            for p in self.params:
                if p.is_2d:
                    for row in p.grad:
                        for j in range(len(row)):
                            row[j] *= scale
                else:
                    for i in range(len(p.grad)):
                        p.grad[i] *= scale
        return norm

    def step(self, lr: Optional[float] = None) -> None:
        if lr is not None:
            self.lr = lr
        self.step_count += 1
        t = self.step_count
        b1, b2 = self.beta1, self.beta2
        bc1 = 1.0 - b1 ** t
        bc2 = 1.0 - b2 ** t
        lr_t = self.lr
        wd = self.weight_decay
        eps = self.eps

        for p, m_buf, v_buf in zip(self.params, self.m, self.v):
            if p.is_2d:
                for i in range(p.rows):
                    p_row = p.data[i]
                    g_row = p.grad[i]
                    m_row = m_buf[i]
                    v_row = v_buf[i]
                    for j in range(p.cols):
                        g = g_row[j]
                        m_val = b1 * m_row[j] + (1.0 - b1) * g
                        v_val = b2 * v_row[j] + (1.0 - b2) * (g * g)
                        m_row[j] = m_val
                        v_row[j] = v_val
                        m_hat = m_val / bc1
                        v_hat = v_val / bc2
                        w = p_row[j]
                        if wd > 0.0:
                            w -= lr_t * wd * w
                        p_row[j] = w - lr_t * m_hat / (math.sqrt(v_hat) + eps)
            else:
                # 1D parameters (biases & LayerNorm scales): no weight decay
                for i in range(p.rows):
                    g = p.grad[i]
                    m_val = b1 * m_buf[i] + (1.0 - b1) * g
                    v_val = b2 * v_buf[i] + (1.0 - b2) * (g * g)
                    m_buf[i] = m_val
                    v_buf[i] = v_val
                    m_hat = m_val / bc1
                    v_hat = v_val / bc2
                    p.data[i] -= lr_t * m_hat / (math.sqrt(v_hat) + eps)


def build_200k_config(vocab_size: int, block_size: int = 32) -> TransformerConfig:
    """
    Returns a TransformerConfig tuned to ~200,000 parameters (~198k-208k depending on vocab_size).
    Default with vocab_size=65, block_size=32 -> 202,641 parameters.
    """
    return TransformerConfig(
        vocab_size=vocab_size,
        block_size=block_size,
        d_model=88,
        n_heads=4,
        n_layers=2,
        d_ff=352,
    )


def save_checkpoint(
    path: str, model: TransformerLM, stoi: Dict[str, int], itos: Dict[int, str]
) -> None:
    payload = {
        "model": model.state_dict(),
        "stoi": stoi,
        "itos": {str(k): v for k, v in itos.items()},
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)


def load_checkpoint(path: str) -> Tuple[TransformerLM, Dict[str, int], Dict[int, str]]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    cfg_dict = payload["model"]["config"]
    cfg = TransformerConfig(**cfg_dict)
    model = TransformerLM(cfg)
    model.load_state_dict(payload["model"])
    stoi = payload["stoi"]
    itos = {int(k): v for k, v in payload["itos"].items()}
    return model, stoi, itos