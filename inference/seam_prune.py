"""Minimal seam-pruning inference reference.

The selectors operate on the projected visual tokens H^(0) that sit between the
vision encoder and the first decoder layer. They only return keep indices; the
caller is responsible for dropping the same rows from token embeddings,
position ids and the attention mask (strip compaction).
"""
from __future__ import annotations

import torch

from .selectors import (
    divprune_select,
    otprune_select,
    vlmpruner_select,
    stprune_select,
)

_FNS = {
    "divprune": divprune_select,
    "otprune": otprune_select,
    "vlmpruner": vlmpruner_select,
    "stprune": stprune_select,
}


@torch.no_grad()
def prune_tokens(tokens: torch.Tensor, keep_ratio: float = 0.5,
                 selector: str = "divprune", seed: int = 0):
    """tokens: [N, C] projected visual tokens.

    Returns (idx, kept) where idx is ascending long indices and
    kept = tokens[idx]. No token value is modified.
    """
    n = tokens.shape[0]
    k = max(1, int(round(n * keep_ratio)))
    if k >= n or selector == "none":
        idx = torch.arange(n, device=tokens.device)
        return idx, tokens[idx]
    if selector == "random":
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(n, generator=g)[:k].to(tokens.device).sort().values
    elif selector in _FNS:
        idx = _FNS[selector](tokens, keep_ratio).to(tokens.device)
    else:
        raise ValueError(f"unknown selector: {selector}")
    return idx, tokens[idx]
