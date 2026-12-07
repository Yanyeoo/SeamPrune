# Attaching the selectors to an agent

The selectors in `inference/selectors/` are pure functions:

```python
idx = xxx_select(toks, keep_ratio)        # toks: [N, C] projected visual tokens H^(0)
kept = toks[idx]                          # ascending, unique indices
```

They run **after the vision projector, before decoder layer 1**, and need no
attention maps, hidden states, keys, or training. In an agent's forward, the
hook replaces the visual token tensor before it is concatenated with the text
tokens:

```python
vit = model.extract_feature(pixel_values)          # [P, 256, C] per frame/tile
toks = vit[off:off + n].reshape(-1, C)
if selector == "divprune":
    idx = divprune_select(toks, keep_ratio)
elif selector == "otprune":
    idx = otprune_select(toks, keep_ratio)
elif selector == "vlmpruner":
    idx = vlmpruner_select(toks, keep_ratio)
elif selector == "stprune":
    idx = stprune_select(toks, keep_ratio)
kept = toks[idx].to(toks.device)
```

Strip compaction means the same rows are dropped from token embeddings,
position ids and the attention mask together. On 3-D mRoPE backbones, keep each
surviving token's original `(t,h,w)` coordinates; rebuilding contiguous
positions after deletion is an integration artifact, not a selection failure.

`eval/navsim/eval_rc_prune.sh` passes `agent.selector`, `agent.keep_ratio`,
`agent.pad_mode` and `agent.prune_seed` to a `recogdrive_prune_agent`-compatible
agent. Selectors other than the four shipped here (`random`, `uniform`,
`uniprune`, `attnfast`, ...) are provided by that external agent; this
repository does not ship trained scorers.
