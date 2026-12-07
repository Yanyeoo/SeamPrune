# Implementation and reproducibility

The paper keeps the method and the results in the foreground. This file collects
the implementation settings that are otherwise scattered across several
supplementary sections, so that reproducing a number requires only one place to
look. Everything is given by name; no internal paths, credentials or artefacts
are listed.

## Settings

| Item | Value |
|---|---|
| Training backbone | ReCogDrive-8B (InternVL encoder + diffusion planner, hidden width 3584). This is the only backbone on which the scorer is fitted. |
| Transfer backbones | ReCogDrive-2B (1536), AutoVLA-3B (Qwen2.5-VL, 2048), and a 4B Qwen3-VL game VLA with 3-D mRoPE. None of their data or weights enters the pruner's training. |
| External checkpoints | `ReCogDrive-VLM-{2B,8B}` and the `ReCogDrive-{2B,8B}-RL` diffusion planner; the game VLA is fine-tuned on the open Pixel2Play / openp2p first-person data. |
| Teacher signal | Prefill text-to-vision attention at decoder layer 12, averaged over heads and over text queries after the visual block, standardized in log space. It is recorded once before any test-set comparison; layer 6 is a separately cached ablation teacher. |
| Scorer | `14 -> 128 -> 128 -> 1` MLP with biases, 18,561 parameters (74.2 KB fp32). The stored file is 22,534 parameters / 90 KB because it also contains an inert budget head that inference never uses. |
| Objective | ListNet ranking loss (softmax cross-entropy against the teacher ranking, tau = 1) plus a top-half binary term (lambda = 0.5) with the median subtracted. Fit takes under 20 minutes on CPU on 7,238 navtrain scenes. |
| Epochs and seeds | 20 epochs, best epoch by held-out Spearman rho. Seeds 0/1/2 for every load-bearing comparison; random and uniform baselines use three independent seeds and a significance claim must hold for each seed. |
| Training caches / splits | 8B SFT cache: 7,238 scenes (6,515/723). 3B / 720-token capacity study: 8,000 scenes (7,200/800). Layer-6 teacher: 8,437 scenes (7,594/843). These are different caches and their absolute rho values are not comparable. |
| Evaluation splits | NAVSIM navtest, all 11,576 scenarios (3B: 11,574); nuScenes open-loop, 2,044 paired samples; Bench2Drive, a fixed-seed 40-route subset of the 220 official routes; FPS firing benchmark, 135 should-fire onsets and 170 hold-fire conditions. |
| Precision and hardware | Backbone inference in bf16; the scorer is fp32. Reported latency is measured on one idle H20. |
| Compaction | Strip only: token embeddings, position ids and the attention mask drop the same rows together; retained token values are never modified. On 3-D mRoPE backbones each surviving token keeps its original `(t,h,w)` coordinates. |
| Warm-up and latency | One arm per process, serial, 24 scenes x 3 repetitions with the first repetition discarded as warm-up (`n = 48` per arm), `cuda.synchronize` around the planner call, raw per-iteration timings persisted. Median and p95 come from that single round; timings from different rounds are never pooled. |
| Paired statistics | For each scenario present in both arms, `diff_i = score_arm(i) - score_np(i)`, `se = std(diff, ddof=1) / sqrt(n)`, `CI95 = mean +/- 1.96 * se`. An interval containing zero is reported as indistinguishable, never as an improvement. |
| Fixed budget | `k = 0.5` throughout. The learned per-scene budget head collapsed to the majority class and ships inert. |
| Selector contract | Input `tokens[N, C]`; output ascending unique keep indices. `keep_ratio = 1.0` is the no-pruning control and still runs through the prune-agent path. |

## Code and data availability

The inference-time selectors, the paired-evaluation harness and the protocol
documents in this repository are released under the MIT license (see
`LICENSE`). Training code, distillation targets, scoring-head fitting, model
weights, training caches, game frames, videos, metric caches and internal
result ledgers are **not** distributed; external checkpoints and devkits are
supplied by the user through `configs/env.example` and remain under their own
licenses.

## Not reproducible from this repository

The three-game firing-benchmark driver, the real-time closed-loop driver and
the training stack are not released. `protocol/FPS_BENCHMARK.md` lists the
runtime fields that still need to be described before the real-time inference
path can be reproduced; `protocol/PAIRED_EVAL.md` gives the full paired-evaluation
protocol used for every number in the paper.
