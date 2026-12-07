"""DivPrune selector (CVPR 2025, Alvar et al.): diversity-based greedy token selection.

Official implementation: https://github.com/vbdi/divprune
Ported from LLaVA/llava/model/llava_arch.py (pairwise_cosine_similarity + DivPrune):

    dist(i, j) = 1 - cos(H_i, H_j)                      # on projected visual embeddings
    s_0        = argmax_i  second_smallest_j dist(i, j) # 1-NN distance to the rest
    s_t        = argmax_i  min_{j in s_<t} dist(i, j)    # farthest-point greedy
    stop when |s| = round(keep_ratio * N)

Returns keep indices in ascending order, matching the interface-layer selector
contract in recogdrive_prune_agent._select().
"""
from __future__ import annotations

import torch


def pairwise_cosine_distance(tokens: torch.Tensor) -> torch.Tensor:
    x = tokens.float()
    x = x / x.norm(dim=1, keepdim=True).clamp_min(1e-8)
    return 1.0 - (x @ x.t())


@torch.no_grad()
def divprune_select(tokens: torch.Tensor, keep_ratio: float) -> torch.Tensor:
    """tokens: [N, C] projected visual tokens H^(0); returns sorted keep indices."""
    n = tokens.shape[0]
    k = max(1, int(round(n * keep_ratio)))
    if k >= n:
        return torch.arange(n, device=tokens.device)
    dist = pairwise_cosine_distance(tokens)
    chosen = torch.empty(k, dtype=torch.long, device=tokens.device)
    for i in range(k):
        if i == 0:
            # exclude self-distance (0) by taking the 2nd smallest of each column
            scores = torch.topk(dist, 2, dim=0, largest=False).values[1, :]
        else:
            rows = torch.index_select(chosen, 0, torch.arange(i, device=dist.device))
            scores = torch.min(torch.index_select(dist, 0, rows), dim=0).values
        chosen[i] = torch.argmax(scores)
    return chosen.sort().values
