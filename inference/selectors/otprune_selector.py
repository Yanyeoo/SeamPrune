"""OTPrune selector (CVPR Findings 2026, Chen et al.) — faithful Algorithm 1 port.

Paper: https://arxiv.org/abs/2602.20205   Code: https://github.com/xiwenc1/OTPrune

OTPrune casts pruning as distribution alignment: minimize the squared 2-Wasserstein
distance between the full and the retained empirical token distributions.  With
zero-mean Gaussian surrogates this becomes a log-determinant objective, which is
monotone submodular and can be maximized greedily with an incremental Cholesky
factorization.  With V in R^{N x d} and W = V V^T (symmetric), the kernel used by
Algorithm 1 is

    K = I + gamma_tilde * W W^T = I + gamma_tilde * W^2,
    K_ij = delta_ij + gamma_tilde * <w_i, w_j>,   w_i = W[i, :]

and the greedy marginal gain is log(d_i^2).  Algorithm 1 (Appendix B):

    d_i^2 <- 1 + gamma_tilde * ||w_i||^2,       c_i <- []
    repeat k times:
        j   <- argmax_{i not in S} d_i^2
        e_i <- (gamma_tilde * <w_j, w_i> - <c_j, c_i>) / d_j
        c_i <- [c_i, e_i],   d_i^2 <- d_i^2 - e_i^2

Because W is symmetric, <w_j, w_i> = (W @ W)[j, i], so the whole inner product
matrix is precomputed once and each greedy step is a single GEMV.

Faithfulness notes:
- Inputs are centered and standardized per embedding dimension (unit variance),
  exactly as Sec. 3.3 requires for Sigma_ii = 1, tr(Sigma) = d.
- gamma_tilde = gamma / (N * k) (Eq. 8), with gamma = 0.01 (paper default,
  Fig. 5 sensitivity).  Override with OTPRUNE_GAMMA.
- This is a pure index selector: no attention, no keys, no hidden-state edits,
  no training, and it runs at the projector->LLM seam (the same pipeline
  position as DivPrune/OTPrune), so it is protocol-compatible with our strip/PAD
  evaluation.

Returns keep indices in ascending order, matching the interface-layer selector
contract in recogdrive_prune_agent._select().
"""
from __future__ import annotations

import os

import torch


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return float(default)


@torch.no_grad()
def otprune_select(tokens: torch.Tensor, keep_ratio: float,
                   gamma: float | None = None) -> torch.Tensor:
    """tokens: [N, C] projected visual tokens H^(0); returns sorted keep indices."""
    n = tokens.shape[0]
    k = max(1, int(round(n * keep_ratio)))
    if k >= n:
        return torch.arange(n, device=tokens.device)

    g = _env_float("OTPRUNE_GAMMA", 0.01) if gamma is None else float(gamma)
    x = tokens.float()
    x = x - x.mean(dim=0, keepdim=True)
    x = x / x.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)

    w = x @ x.t()                       # [N, N], symmetric PSD
    gram = w @ w                        # W W^T; gram[j, i] = <w_j, w_i>
    g_tilde = g / (n * k)

    d2 = 1.0 + g_tilde * gram.diagonal().clone()
    coeff = torch.empty(n, k, dtype=x.dtype, device=x.device)
    chosen = torch.empty(k, dtype=torch.long, device=x.device)
    taken = torch.zeros(n, dtype=torch.bool, device=x.device)

    for t in range(k):
        j = int(torch.argmax(d2.masked_fill(taken, float("-inf"))).item())
        dj = torch.sqrt(d2[j].clamp_min(1e-6))
        num = g_tilde * gram[j]         # [N]
        if t:
            num = num - coeff[:, :t] @ coeff[j, :t]
        e = num / dj
        coeff[:, t] = e
        # K is positive definite, so d2 >= 1 in exact arithmetic; clamp only
        # guards against fp32 round-off accumulated over k Cholesky steps.
        d2 = (d2 - e * e).clamp_min(1e-6)
        chosen[t] = j
        taken[j] = True

    return chosen.sort().values
