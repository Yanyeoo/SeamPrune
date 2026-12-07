# Paired evaluation protocol

Every number that compares two arms must come from a **paired** run. Pooling two
independently collected rounds, or comparing against a differently wired
baseline, invalidates the interval.

## Arms

The six-shard wave in `eval/navsim/wave_rc_pair2.sh` uses these defaults:

| tag | `keep_ratio` | `selector` | `pad_mode` | attention layer |
|---|---|---|---|---|
| `np` | 1.0 | `random` | `official` | 12 |
| `dp50` | 0.5 | `divprune` | `strip` | 12 |
| `ot50` | 0.5 | `otprune` | `strip` | 12 |
| `vlm50` | 0.5 | `vlmpruner` | `strip` | 12 |
| `st50` | 0.5 | `stprune` | `strip` | 12 |

The `np` arm deliberately runs through the **same prune-agent path** with
`keep_ratio=1.0`. A separate, unmodified agent invocation is not a valid
control, because it can differ in prompt construction, batching and noise.

## Controlled variables

* Same split shards `navtest_rc6_sh{0..5}`, same scenario tokens.
* Same prompt, same frames, identical diffusion noise for paired arms.
* Fixed keep budget `k=0.5` throughout; the budget head is inert.
* Same backbone size, checkpoint, GPU assignment and scorer version within one
  wave.
* `ARMSPEC` overrides the default arm list; keep the `np` arm present in every
  wave, otherwise `rc_pair_stats.py` cannot compute deltas.

## Strip compaction contract

A selector only returns ascending, unique keep indices. The caller must drop
the same rows from token embeddings, position ids and the attention mask
together. Never pad-substitute a deleted token: that changes the sequence the
decoder sees and is a different method.

On 3-D mRoPE backbones, keep each surviving token's original `(t,h,w)`
coordinates. Rebuilding contiguous positions after deletion is an integration
artifact, not a selection failure. See `inference/SEAM_HOOK.md`.

## Statistics

For each scenario token present in both arms:

```
diff_i = score_arm(i) - score_np(i)
mean   = sum(diff_i) / n
se     = std(diff_i, ddof=1) / sqrt(n)
ci95   = [mean - 1.96*se, mean + 1.96*se]
```

`eval/navsim/rc_pair_stats.py` prints `n`, `n_paired`, mean PDMS, `delta`, `se`,
the 95% interval and exact-agreement rate, and writes `rcp_summary.csv`.

Reporting rules:

* A 95% interval containing zero is reported as **indistinguishable**, never as
  an improvement or a win.
* Efficiency / latency numbers come from **one serial round**; do not pool them
  across shards or rounds, and state warm-up exclusion explicitly.
* `vlmpruner` and `stprune` are **seam-adapted** reproductions: the published
  methods act inside the LLM decoder, while here only their selection rules are
  applied to projected seam tokens. Label them accordingly in every table.
* This repository ships no trained scorer; selectors named outside the four
  shipped here are provided by the external compatible agent.

## Reproduce

```bash
cp configs/env.example env.sh   # edit every /path/to/... entry
source env.sh

# one arm, one shard
SIZE=8b GPUS="0" TAG=demo_ot50 SPLIT=navtest_rc6_sh0 \
  KR=0.5 SEL=otprune PAD=strip bash eval/navsim/eval_rc_prune.sh

# full paired wave
GPUSET="0 1 2 3 4 5 6 7" SLOTS=1 SIZES="8b" \
  bash eval/navsim/wave_rc_pair2.sh

python eval/navsim/rc_pair_stats.py --root "$SEAM_REPO_ROOT/results/raw"
```

The wave is idempotent: an existing per-shard CSV is skipped. Do not edit
`eval_recogdrive.sh` or `wave_rc_pair2.sh` while a wave is running (bash reads
scripts incrementally). Before pushing, run `python tools/check_release.py`.
