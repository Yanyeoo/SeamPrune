"""ST-Prune (arXiv:2604.19145) — seam-adapted MTP + RSP selector.

Paper: https://arxiv.org/abs/2604.19145

Faithfully implemented equations:
  MTP (Sec. 4.2, Eq. 3-6):
      S_tem(t,p) = ||x_{t,p} - xbar_p||^2 + exp(alpha * t / T)   # both min-max
      s_1 = argmax_i [ ||x_i|| + lambda_1 * S_tem(i) ]           # seed
      s_m = argmin_i { max_{j in S} sim(x_i,x_j) + lambda_1 * (1 - S_tem(i)) }
  RSP (Sec. 4.3, Eq. 7-9):
      S_spa(v,p) = 1 - 0.5 * ( max_k sim(x_{v,p}, x_{v+1,k})
                             + max_k sim(x_{v,p}, x_{v-1,k}) )  # ring neighbours
      same seed-then-expand form with lambda_2 and per-view selection.

Defaults: alpha=2, lambda_1=0.6, lambda_2=0.8 (Sec. 5.1.4).

ADAPTATION (must be labelled "seam-adapted", not the original method):
- The paper prunes *inside* the LLM (Table 7 shows that position is best) on a
  V x T x P x C multi-view/multi-frame tensor.  Our seam exposes [N, C] with
  N = V*T*256, so the layout is inferred as (views, frames, 256 patches) with
  views=1 by default; override with STPRUNE_VIEWS / STPRUNE_PATCHES.
- With a single camera there is no ring of 6 surround views (Front_Left ...
  Back_Left).  RSP therefore uses 6 pseudo-views formed by splitting the 16x16
  patch grid into vertical sectors; the ring adjacency is (g-1, g+1) mod 6.
  Override with STPRUNE_PSEUDO_VIEWS.
- Norm and S_tem are min-max normalized to [0,1] before being combined, so the
  lambda*(1-S) penalty is scale-consistent (the paper normalizes the two terms
  of S_tem independently but leaves the norm unscaled).
- Budget: MTP keeps round(N*sqrt(keep_ratio)) and RSP keeps round(N*keep_ratio),
  i.e. the balanced 50%/50% (25% budget) and 32%/32% (10% budget) allocation
  found best in the paper's Table 5.
- Selection is a pure index operation; no token recycling or position
  restoration is performed, which keeps it compatible with PAD=strip.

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


def _seed_expand(cos: torch.Tensor, seed_score: torch.Tensor,
                 prior: torch.Tensor, lam: float, k: int) -> torch.Tensor:
    """Eq. 4/5 (or Eq. 8/9): seed by importance, then expand by penalized max-min."""
    m = cos.shape[0]
    k = min(max(1, k), m)
    picked = torch.zeros(m, dtype=torch.bool, device=cos.device)
    seed = int(torch.argmax(seed_score).item())
    picked[seed] = True
    maxsim = cos[:, seed].clone()
    for _ in range(1, k):
        score = maxsim + lam * (1.0 - prior)
        j = int(torch.argmin(score.masked_fill(picked, float("inf"))).item())
        picked[j] = True
        maxsim = torch.maximum(maxsim, cos[:, j])
    return picked


@torch.no_grad()
def stprune_select(tokens: torch.Tensor, keep_ratio: float) -> torch.Tensor:
    """tokens: [N, C] projected visual tokens H^(0); returns sorted keep indices."""
    n = tokens.shape[0]
    k = max(1, int(round(n * keep_ratio)))
    if k >= n:
        return torch.arange(n, device=tokens.device)

    views = max(1, _env_int("STPRUNE_VIEWS", 1))
    patches = max(1, _env_int("STPRUNE_PATCHES", 256))
    side = max(1, _env_int("STPRUNE_GRID_SIDE", 16))
    pseudo_views = max(2, _env_int("STPRUNE_PSEUDO_VIEWS", 6))
    alpha = _env_float("STPRUNE_ALPHA", 2.0)
    lam1 = _env_float("STPRUNE_LAMBDA1", 0.6)
    lam2 = _env_float("STPRUNE_LAMBDA2", 0.8)

    if n % (views * patches) == 0:
        t_frames = n // (views * patches)
    else:  # degenerate layout: one view, one frame, all tokens are patches
        views, t_frames, patches = 1, 1, n

    h = tokens.float()
    k1 = max(k, int(round(n * (keep_ratio ** 0.5))))
    per_view = t_frames * patches

    # ---------------- Stage 1: MTP (coarse temporal distillation) ----------
    mtp_idx: list[torch.Tensor] = []
    for v in range(views):
        x = h[v * per_view:(v + 1) * per_view].reshape(t_frames, patches, -1)
        motion = ((x - x.mean(dim=0, keepdim=True)) ** 2).sum(dim=-1)   # [T, P]
        t_idx = torch.arange(t_frames, device=h.device, dtype=h.dtype)
        recency = torch.exp(alpha * t_idx / t_frames)[:, None].expand(t_frames, patches)
        s_tem = ((_minmax(motion) + _minmax(recency)) * 0.5).reshape(-1)
        flat = x.reshape(-1, x.shape[-1])
        cos = _cosine(flat)
        norm = _minmax(flat.norm(dim=-1))
        k1_v = max(1, int(round(per_view * (keep_ratio ** 0.5))))
        picked = _seed_expand(cos, norm + lam1 * s_tem, s_tem, lam1, k1_v)
        mtp_idx.append(picked.nonzero().flatten() + v * per_view)
    cand = torch.cat(mtp_idx)
    cand = cand[:k1] if cand.numel() > k1 else cand

    # ---------------- Stage 2: RSP (ring-view spatial refinement) ---------
    hc = h[cand]
    cos_c = _cosine(hc)
    norm_c = _minmax(hc.norm(dim=-1))
    p_local = cand % patches
    if side * side == patches:
        gx = p_local % side
        groups = (gx * pseudo_views) // side
    else:
        groups = (p_local * pseudo_views) // patches

    # Bilateral cross-view similarity (Eq. 7).  Empty neighbour -> sim 0.
    s_spa = torch.ones(cand.numel(), device=h.device, dtype=h.dtype)
    for g in range(pseudo_views):
        rows = (groups == g).nonzero().flatten()
        if rows.numel() == 0:
            continue
        left = (groups == (g - 1) % pseudo_views).nonzero().flatten()
        right = (groups == (g + 1) % pseudo_views).nonzero().flatten()
        sl = cos_c[rows][:, left].max(dim=1).values if left.numel() else torch.zeros_like(s_spa[rows])
        sr = cos_c[rows][:, right].max(dim=1).values if right.numel() else torch.zeros_like(s_spa[rows])
        s_spa[rows] = (1.0 - 0.5 * (sl + sr)).clamp(0.0, 1.0)

    picked = torch.zeros(cand.numel(), dtype=torch.bool, device=h.device)
    for g in range(pseudo_views):
        rows = (groups == g).nonzero().flatten()
        if rows.numel() == 0:
            continue
        quota = min(rows.numel(), max(1, int(round(k * rows.numel() / cand.numel()))))
        sub_cos = cos_c[rows][:, rows]
        sub_picked = _seed_expand(
            sub_cos,
            norm_c[rows] + lam2 * s_spa[rows],
            s_spa[rows],
            lam2,
            quota,
        )
        picked[rows[sub_picked.nonzero().flatten()]] = True

    # Exact budget: fill by S_spa (spatially unique first) or trim the weakest.
    rank = s_spa - 1e-6 * torch.arange(cand.numel(), device=h.device, dtype=s_spa.dtype)
    order = torch.argsort(rank, descending=True)
    if int(picked.sum().item()) < k:
        extra = order[~picked[order]][:k - int(picked.sum().item())]
        picked[extra] = True
    elif int(picked.sum().item()) > k:
        keep = order[picked[order]][:k]
        picked.zero_()
        picked[keep] = True

    return cand[picked.nonzero().flatten()].sort().values
