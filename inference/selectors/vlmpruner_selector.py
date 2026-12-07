"""VLM-Pruner (arXiv:2512.02700) — seam-adapted BSS / centrifugal selector.

Paper: https://arxiv.org/abs/2512.02700  Code: https://github.com/Casey-bit/VLMPruner

Faithfully implemented stages (Sec. 3.2, Algorithm 1):
  1. top-q highest-variance channels -> H~, M = cosine(H~, H~)              (Eq. 3)
  2. kappa max-min pivots in key space:
         j_1   = argmax_j ||K_j||_1
         j_t   = argmax_j min_{j' in S} ||K_j - K_j'||_2                    (Eq. 6)
  3. BSS-modulated parallel greedy selection:
         delta_i   = min_{j in S} D^sp_ij,  delta_bar_i = delta_i / Dmax     (Eq. 5)
         M~_ij    = M_ij (1 + lambda delta_bar_i)
         r_i      = 1 - max_{j in S} M~_ij                                  (Eq. 7)
         accept i (in batches of B, ranked by r_i) if max_j M~_ij < tau(t)  (Eq. 8)
         tau(0)=0.8, tau(t+1)=tau(t)+0.1

Defaults: q=256, kappa=4, lambda=0.5, tau0=0.8, dtau=0.1, B=16 (Sec. 4.2).

ADAPTATION (must be labelled "seam-adapted", not the original method):
- The official method prunes *inside* the LLM at layer 2 and needs the layer-1
  attention keys K; it explicitly cannot prune at layer 0 (Sec. 7.6).  At the
  vision-language seam only H^(0) exists, so K is proxied by the top-q variance
  channels of H itself.
- Spatial coordinates use the paper's 3D (height, width, frame) extension for
  video: each 256-token tile is a 16x16 grid, the tile index is the third axis.
  Dmax = sqrt(H^2 + W^2 + (z_scale * T)^2).  Override with VLMPRUNER_Z_SCALE.
- Stage 3 (SWA, beta=0.3) rewrites the retained hidden states, which the idx-only
  selector contract cannot express; all our arms delete tokens only, so SWA is
  deliberately omitted (the paper's Table 13 shows the method stays competitive
  without it).
- Greedy candidates are admitted in vectorized batches of B instead of a Python
  per-token loop; a final rank-based fill guarantees exactly k kept tokens if the
  annealed threshold saturates.

Returns keep indices in ascending order; never modifies the kept token values.
"""
from __future__ import annotations

import os

import torch


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return float(default)


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return int(default)


def _minmax(x: torch.Tensor) -> torch.Tensor:
    lo, hi = x.min(), x.max()
    if not torch.isfinite(lo) or not torch.isfinite(hi) or hi <= lo:
        return torch.zeros_like(x)
    return (x - lo) / (hi - lo)


def _cosine(x: torch.Tensor) -> torch.Tensor:
    y = torch.nn.functional.normalize(x.float(), dim=-1)
    return y @ y.t()


def _spatial_distance(n: int, side: int, z_scale: float, device) -> tuple[torch.Tensor, float]:
    p = torch.arange(n, device=device)
    gx = p % side
    gy = (p // side) % side
    gz = (p // (side * side)).float() * z_scale
    dx = (gx[:, None] - gx[None, :]).float()
    dy = (gy[:, None] - gy[None, :]).float()
    dz = gz[:, None] - gz[None, :]
    d = torch.sqrt(dx * dx + dy * dy + dz * dz)
    dmax = float(((side ** 2 + side ** 2 + (z_scale * max(1, n // (side * side))) ** 2) ** 0.5))
    return d, max(dmax, 1e-6)


@torch.no_grad()
def vlmpruner_select(tokens: torch.Tensor, keep_ratio: float) -> torch.Tensor:
    """tokens: [N, C] projected visual tokens H^(0); returns sorted keep indices."""
    n, c = tokens.shape
    k = max(1, int(round(n * keep_ratio)))
    if k >= n:
        return torch.arange(n, device=tokens.device)

    q = min(_env_int("VLMPRUNER_Q", 256), c)
    kappa = min(_env_int("VLMPRUNER_PIVOTS", 4), k)
    lam = _env_float("VLMPRUNER_LAMBDA", 0.5)
    tau0 = _env_float("VLMPRUNER_TAU0", 0.8)
    dtau = _env_float("VLMPRUNER_DTAU", 0.1)
    batch = max(1, _env_int("VLMPRUNER_BATCH", 16))
    side = max(1, _env_int("VLMPRUNER_GRID_SIDE", 16))
    z_scale = _env_float("VLMPRUNER_Z_SCALE", 1.0)

    h = tokens.float()
    var = h.var(dim=0, unbiased=False)
    chan = var.topk(q).indices
    h_red = h[:, chan]                       # H~ ; also used as the K proxy
    m = _cosine(h_red)                      # [N, N] Eq. 3
    dsp, dmax = _spatial_distance(n, side, z_scale, h.device)   # Eq. 2 (3D)

    # ---- Stage 1: max-min pivot initialization (Eq. 6) ----
    selected = torch.zeros(n, dtype=torch.bool, device=h.device)
    j = int(h_red.abs().sum(dim=1).argmax().item())   # argmax ||K_j||_1, K proxy = H~
    selected[j] = True
    kdist = None
    for _ in range(1, kappa):
        dk = torch.cdist(h_red, h_red[j:j + 1]).squeeze(1)       # [N]
        kdist = dk if kdist is None else torch.minimum(kdist, dk)
        scores = kdist.masked_fill(selected, float("-inf"))
        j = int(scores.argmax().item())
        selected[j] = True

    # ---- Stage 2: BSS-modulated parallel greedy (Eq. 5/7/8) ----
    tau = tau0
    max_loops = max(8, (k // batch + 8))
    for _ in range(max_loops):
        if int(selected.sum().item()) >= k:
            break
        s_idx = selected.nonzero().flatten()
        delta = dsp[:, s_idx].min(dim=1).values / dmax
        max_m = m[:, s_idx].max(dim=1).values
        m_tilde = max_m * (1.0 + lam * delta)
        r = 1.0 - m_tilde
        r = r.masked_fill(selected, float("-inf"))
        order = torch.argsort(r, descending=True)
        eligible = order[(m_tilde[order] < tau) & (~selected[order])]
        take = eligible[:min(batch, k - int(selected.sum().item()))]
        if take.numel() == 0:
            tau += dtau
            continue
        selected[take] = True
        tau += dtau

    # Threshold saturation fallback: keep exactly k, ranked by non-duplication r.
    if int(selected.sum().item()) < k:
        s_idx = selected.nonzero().flatten()
        delta = dsp[:, s_idx].min(dim=1).values / dmax
        max_m = m[:, s_idx].max(dim=1).values
        r = 1.0 - max_m * (1.0 + lam * delta)
        r = r.masked_fill(selected, float("-inf"))
        need = k - int(selected.sum().item())
        selected[torch.argsort(r, descending=True)[:need]] = True

    return selected.nonzero().flatten().sort().values
