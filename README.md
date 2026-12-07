<h1 align="center">SeamPrune: One Visual-Token Pruner for Any Driving VLA</h1>

<p align="center">
  <a href="https://yanyeoo.github.io/"><img src="https://img.shields.io/badge/Project_Page-0077ff?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/XXXX.XXXXX"><img src="https://img.shields.io/badge/Technical_Report-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="Technical Report"></a>
  <a href="protocol/REPRODUCIBILITY.md"><img src="https://img.shields.io/badge/Protocol-4c566a?style=for-the-badge&logo=gitbook&logoColor=white" alt="Protocol"></a>
</p>

<p align="center">
  <a href="docs/teaser.png"><img src="docs/teaser.png" width="100%" alt="SeamPrune: ego speed and paired 40-route deltas under pinned seeds"></a>
</p>

**SeamPrune** learns the visual-token ranking at the vision&ndash;language interface and cuts
**before any language-model layer runs**. An **18,561-parameter** MLP reads **14 width-free
statistics** (**11** on single-frame layouts), stores a **90 KB** checkpoint, and strips the
deleted rows from embeddings, position ids and attention mask together so each surviving token
keeps its original **(t,h,w)** coordinates. The paper reports **1.27&times; / 1.45&times;**
end-to-end speedup at 50% / 30% keep. This repository ships the **inference-time pruning logic
and the paired-evaluation harness**; training code, distilled weights, model checkpoints, data
and internal result ledgers are deliberately **not** included.

<a id="overview"></a>

## Overview

- **Zero LLM layers before the cut:** The scorer reads only interface statistics computed on
  the projector output, never hidden width `d` and never a decoder pass; the layer-12 attention
  teacher is used once during training.
- **One checkpoint, any backbone at a fixed layout:** Verified across two LLM families and
  widths 1536&ndash;3584 (ReCogDrive-8B training backbone; ReCogDrive-2B and AutoVLA-3B
  zero-retrain targets). On one camera and one frame, three statistics are constant and the
  masked 11-d variant applies.
- **Compacted, never padded:** Pruned sequences are **stripped**, not pad-substituted; the
  official pad path costs 12&ndash;15 points on the 2B backbone, enough to invert conclusions.
- **Paired, full-split evaluation:** On all **11,576** NAVSIM navtest scenarios with identical
  diffusion noise, keeping half and 30% of visual tokens costs only **0.06** and **0.05** PDMS
  points, both intervals containing zero; random and uniform pruning at the same budgets lose
  **5.08** and **4.21** points.
- **Zero-retraining transfer:** The same driving-distilled weights load unchanged onto a 4B
  game-playing VLA across three first-person games; keeping 3-D mRoPE coordinates on deletion
  is load-bearing (**+31.1 pp**), and per-domain distillation does not help.

<a id="deltas"></a>

## Key reported deltas

The paper's load-bearing gains, restated as percentages for quick scanning. No new measurement
is introduced here: every value is a restatement of a number already reported in the paper or
on the project page.

- **+31.1 pp** firing rate from keeping the original 3-D mRoPE `(t,h,w)` coordinates on
  deletion, with the selector held fixed.
- **+39.4** closed-loop route completion points (40 paired routes, 95% CI `[+4.3, +74.6]`),
  with the driving penalty unchanged.
- **+27% / +45%** end-to-end speedup at 50% / 30% keep (`1.27x` / `1.45x`), from one serial
  H20 round.
- **+27.8%** real-time kills per round (23 vs. 18 over five five-minute rounds), a qualitative
  clip statistic, not a paired significance test.

## Components & System Requirements

| Path | Purpose |
|---|---|
| `inference/selectors/` | Four training-free seam selectors: DivPrune, OTPrune, VLM-Pruner (seam-adapted), ST-Prune (seam-adapted). Each takes `tokens[N,C]` + `keep_ratio` and returns sorted keep indices. |
| `inference/seam_prune.py` | Minimal reference entry point: `prune_tokens()` returns `(idx, kept)`; no backbone dependency. |
| `inference/SEAM_HOOK.md` | How to attach the selectors to an agent's projector→decoder forward. |
| `eval/navsim/` | Paired full-split PDMS evaluation: single-arm entry, six-shard wave runner, paired statistics, and the low-level NAVSIM scorer wrapper. All paths are environment variables. |
| `eval/fps/` | A ViZDoom / transformers reference rollout for the first-person-game inference path, plus its protocol notes. |
| `protocol/` | Paired-evaluation and FPS benchmark protocols, plus `REPRODUCIBILITY.md` (all implementation settings and the code / data availability statement). |
| `tests/` | CPU contract tests for all selectors. |
| `tools/check_release.py` | Pre-push scan for excluded artefacts. |

You must supply these yourself; the scripts fail fast with a clear message when one is missing.

1. The NAVSIM-compatible ReCogDrive fork (`RECOGDRIVE_ROOT`), including
   `navsim/planning/script/run_pdm_score_recogdrive.py`.
2. The VLM and planner checkpoints under `MODEL_ROOT` (the wrapper checks
   `ReCogDrive-VLM-{2B,8B}/config.json` and the RL planner checkpoint).
3. `METRIC_CACHE`, `NUPLAN_MAPS_ROOT`, `OPENSCENE_DATA_ROOT`.
4. A Python environment with `navsim`, `torch`, `pandas`, `numpy`, `Pillow`.
5. For the FPS reference rollout: a game VLA checkpoint, the `gamescaling_code`
   package (with `parse_action` and the system prompt), and optionally ViZDoom.

> [!IMPORTANT]
> **What is NOT included:** any training script or training configuration; scorer / backbone /
> planner weights (`*.pt`, `*.ckpt`, `*.safetensors`), training data, metric caches, game frames
> and videos; the third-party NAVSIM/ReCogDrive fork itself; internal handoff notes, result
> ledgers, internal absolute paths, credentials, or any conference/review-status wording.

<a id="quick-start"></a>

## Quick Start

Install once, then run the CPU contract tests and the release scan before pushing anything.

### 1. Clone and configure

```bash
git clone https://github.com/Yanyeoo/SeamPrune.git
cd SeamPrune
cp configs/env.example env.sh      # edit all /path/to/... entries
source env.sh
```

### 2. Verify the checkout

```bash
python -m unittest discover -s tests -v     # CPU selector contract tests
python tools/check_release.py               # pre-push scan
```

### 3. Run one paired NAVSIM arm (one shard)

```bash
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

### 4. FPS reference rollout

```bash
python eval/fps/game_rollout.py --model "$GAME_MODEL" --episodes 1 --max-steps 20 --out ./fps_out
```

`--prompt` and `--gamescaling-code` fall back to `GAME_PROMPT` and `GAMESCALING_CODE`.

<details>
<summary>Notes: what the FPS rollout is and is not</summary>

- The script is the public reference implementation of the single-step inference path
  (transformers `generate`, history frames, action parsing, ViZDoom execution).
- It is **not** the final three-game firing-benchmark driver; that driver and its
  training/runtime configuration are not released here.
- `protocol/FPS_BENCHMARK.md` lists the fields that must be confirmed before reproducing the
  paper's firing-rate table.

</details>

<a id="documentation"></a>

## Documentation

| Guide | Contents |
|---|---|
| [01 · Seam hook](inference/SEAM_HOOK.md) | Attaching selectors to the projector→decoder forward |
| [02 · Paired evaluation](protocol/PAIRED_EVAL.md) | Pairing, statistics, reporting rules |
| [03 · Reproducibility](protocol/REPRODUCIBILITY.md) | Implementation settings and code / data availability |
| [04 · FPS benchmark](protocol/FPS_BENCHMARK.md) | Relation to the paper's benchmark and required fields |
| [05 · FPS rollout](eval/fps/README.md) | Reference rollout usage |

<details>
<summary>Directory structure</summary>

```text
SeamPrune/
├── README.md / LICENSE / requirements.txt
├── docs/                         Teaser (teaser.png)
├── configs/env.example           Environment template
├── inference/
│   ├── selectors/               DivPrune · OTPrune · VLM-Pruner · ST-Prune
│   ├── seam_prune.py            prune_tokens() reference entry
│   └── SEAM_HOOK.md
├── eval/
│   ├── navsim/                  Single-arm, wave runner, paired stats, scorer wrapper
│   └── fps/                     Reference rollout and protocol notes
├── protocol/                    PAIRED_EVAL · REPRODUCIBILITY · FPS_BENCHMARK
├── tests/                       CPU selector contract tests
└── tools/check_release.py       Pre-push artefact scan
```

</details>

## Evaluation protocol (load-bearing)

- Every comparison is **paired**: same scenario, same prompt/frame, identical diffusion noise;
  the `np` arm runs through the same prune-agent path with `keep_ratio=1.0`.
- Pruned sequences are **compacted (strip)**; token values, position ids and the attention mask
  are dropped together, keeping each surviving token's original coordinates. Never
  pad-substitute.
- A 95% interval containing zero is reported as indistinguishable, never as an improvement.
  Efficiency numbers come from one serial round and are not pooled across rounds.
- `vlmpruner` and `stprune` are **seam-adapted** reproductions: the published methods act
  inside the LLM decoder; here only their selection rules are applied to the projected seam
  tokens. Label them accordingly in any table.

## License

MIT (see `LICENSE`). Third-party backbones, simulators and evaluation devkits are not
distributed here and remain under their own licenses.
