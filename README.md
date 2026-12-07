<div align="center">
  <h1>SeamPrune</h1>
  <p><b>One Visual-Token Pruner for Any Driving VLA</b></p>
</div>
<hr>

<div align="center" style="line-height: 1.4; font-size:16px; margin-top: 30px;">
  <a href="https://yanyeoo.github.io/" target="_blank" style="margin: 2px;">🌐 Project Page</a> |
  <a href="https://arxiv.org/abs/XXXX.XXXXX" target="_blank" style="margin: 2px;">📄 Technical Report</a> |
  <a href="https://github.com/Yanyeoo/SeamPrune" target="_blank" style="margin: 2px;">🐙 GitHub</a> |
  <a href="./LICENSE" style="margin: 2px;">📄 License: MIT</a>
</div>

# Meet SeamPrune

Driving vision-language-action models spend their inference on thousands of visual tokens.
Most pruning methods read attention to decide what to drop, which means those language-model
layers are already paid; a fixed rule at the vision–language interface avoids that cost but
does not travel as a trained scorer. SeamPrune learns the score at that interface.

An **18,561-parameter** MLP reads **14 width-free statistics** (**11** on single-frame
layouts), learns a fixed layer-12 attention ranking once, and cuts **before any language-model
layer runs**. The stored module is a **90 KB** checkpoint plus **112 bytes** of normalization
metadata. Because the input never references hidden width, one checkpoint loads onto any
backbone at a fixed token layout.

Deletion is **strip compaction**: the same rows are dropped from token embeddings, position
ids and the attention mask together, so every surviving token keeps its original **(t,h,w)**
coordinates. Rebuilding contiguous positions after deletion is an integration artifact, not a
selection failure.

<p align="center">
  <img width="100%" src="docs/teaser.png" alt="SeamPrune: ego speed and paired 40-route deltas under pinned seeds">
</p>

## How to Use

- The project page with demos and figures: https://yanyeoo.github.io/
- The technical report: https://arxiv.org/abs/XXXX.XXXXX
- The inference-time selectors and the paired-evaluation harness live in this repository:

```bash
git clone https://github.com/Yanyeoo/SeamPrune.git
cd SeamPrune
cp configs/env.example env.sh      # edit all /path/to/... entries
source env.sh
```

## Benchmarks

On all **11,576** NAVSIM navtest scenarios with identical diffusion noise, keeping half and
30% of the visual tokens costs only **0.06** and **0.05** PDMS points — both intervals contain
zero — while random and uniform pruning at the same budgets lose **5.08** and **4.21** points.
The method runs at **1.27×** and **1.45×** end-to-end on one serial H20 round.

<p align="center">
  <img width="100%" src="docs/chart_pdms.svg" alt="Paired PDMS deltas at 50% keep with confidence intervals">
</p>

<p align="center">
  <img width="100%" src="docs/chart_speed.svg" alt="H20 median latency and speedups across arms">
</p>

<p align="center">
  <img width="100%" src="docs/chart_routes.svg" alt="Bench2Drive paired route completion deltas">
</p>

> **Evaluation Methodology Notes**:
> - **Paired by construction**: same scenario, same prompt/frame, identical diffusion noise; the
>   `np` arm runs through the same prune-agent path with `keep_ratio=1.0`.
> - **Strip, never pad**: token values, position ids and the attention mask are dropped together.
>   The official pad path costs 12–15 points on the 2B backbone, enough to invert conclusions.
> - **Intervals**: a 95% interval containing zero is reported as statistically indistinguishable,
>   never as an improvement.
> - **Latency**: one idle H20, one serial round, median / p95 over `n=48` per arm; efficiency
>   numbers are not pooled across rounds.
> - **Seam-adapted baselines**: `vlmpruner` and `stprune` reproduce only the selection rules of
>   the published methods, applied to the projected seam tokens. Label them accordingly.

## Local Deployment Guide

The selectors are pure functions on the projected visual tokens `H^(0)` that sit between the
vision encoder and the first decoder layer. They need no attention maps, hidden states, keys or
training.

### Minimal example

```python
from inference.seam_prune import prune_tokens

idx, kept = prune_tokens(tokens, keep_ratio=0.5, selector="otprune")   # tokens: [N, C]
```

`idx` is ascending and unique, and no token value is modified.

### Seam hook

```python
vit = model.extract_feature(pixel_values)          # [P, 256, C] per frame/tile
toks = vit[off:off + n].reshape(-1, C)
idx = otprune_select(toks, keep_ratio)             # before decoder layer 1
kept = toks[idx]
```

See [inference/SEAM_HOOK.md](inference/SEAM_HOOK.md) for the full hook and the strip-compaction
rules on 3-D mRoPE backbones.

### Selectors

| Selector | Function | Notes |
|---|---|---|
| `divprune` | `divprune_select` | Diversity-based, training-free |
| `otprune` | `otprune_select` | Optimal-transport based, training-free |
| `vlmpruner` | `vlmpruner_select` | Seam-adapted reproduction of VLM-Pruner |
| `stprune` | `stprune_select` | Seam-adapted reproduction of ST-Prune |
| `random` / `none` | built in | Seeded random baseline and the unpruned path |

### Inference parameters

We recommend `keep_ratio=0.5` for the reported operating point (0.06 PDMS points, 1.27×
end-to-end) and `keep_ratio=0.3` for the aggressive setting (0.05 points, 1.45×). `PAD=strip`
is mandatory; `random` is seeded through `agent.prune_seed` for reproducibility.

## Paired Evaluation

Verify the checkout, then run one arm on one shard:

```bash
python -m unittest discover -s tests -v     # CPU selector contract tests
python tools/check_release.py               # pre-push artefact scan

SIZE=8b GPUS="0" TAG=demo_ot50 SPLIT=navtest_rc6_sh0 \
  KR=0.5 SEL=otprune PAD=strip bash eval/navsim/eval_rc_prune.sh
```

Six-shard wave for several arms:

```bash
GPUSET="0 1 2 3 4 5 6 7" SLOTS=1 SIZES="8b" \
  ARMSPEC="ot50|0.5|otprune|strip|12 vlm50|0.5|vlmpruner|strip|12 st50|0.5|stprune|strip|12" \
  bash eval/navsim/wave_rc_pair2.sh
```

Then `python eval/navsim/rc_pair_stats.py --root "$SEAM_REPO_ROOT/results/raw"` prints `n`,
`ΔPDMS`, `se`, 95% CI and agreement against the `np` arm.

You must supply the external prerequisites yourself; the scripts fail fast with a clear message
when one is missing: the NAVSIM-compatible ReCogDrive fork (`RECOGDRIVE_ROOT`), the VLM and
planner checkpoints (`MODEL_ROOT`), `METRIC_CACHE`, `NUPLAN_MAPS_ROOT`, `OPENSCENE_DATA_ROOT`,
and a Python environment with `navsim`, `torch`, `pandas`, `numpy`, `Pillow`.

## Documentation

| Guide | Contents |
|---|---|
| [Seam hook](inference/SEAM_HOOK.md) | Attaching selectors to the projector→decoder forward |
| [Paired evaluation](protocol/PAIRED_EVAL.md) | Pairing, statistics, reporting rules |
| [Reproducibility](protocol/REPRODUCIBILITY.md) | Implementation settings and code / data availability |

> [!IMPORTANT]
> **What is NOT included:** any training script or training configuration; scorer / backbone /
> planner weights (`*.pt`, `*.ckpt`, `*.safetensors`), training data, metric caches and videos;
> the third-party NAVSIM/ReCogDrive fork itself; internal handoff notes, result ledgers,
> internal absolute paths, credentials, or any conference/review-status wording. The three-game
> firing-benchmark driver and the real-time closed-loop driver are not released.

## Citation

```bibtex
@article{deng2026seamprune,
  title   = {SeamPrune: One Visual-Token Pruner for Any Driving VLA},
  author  = {Jiayan Deng and Zhengnan Deng and Peng Xu and Pei Long and Shaohua Wan},
  journal = {arXiv preprint},
  year    = {2026},
  eprint  = {XXXX.XXXXX},
  archivePrefix = {arXiv}
}
```

## Contact Us

Open an issue at [github.com/Yanyeoo/SeamPrune/issues](https://github.com/Yanyeoo/SeamPrune/issues).

## License

MIT (see [LICENSE](LICENSE)). Third-party backbones, simulators and evaluation devkits are not
distributed here and remain under their own licenses.
