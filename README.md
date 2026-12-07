# SeamPrune — inference and evaluation code

This repository contains the **inference-time pruning logic and the evaluation
harness** for SeamPrune. Training code, model weights, training data, internal
paths and internal result ledgers are deliberately **not** included.

## What is included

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

## What is NOT included

- Any training script (`train_*.py`, distillation, GRPO, budget-head fitting) or training configuration.
- Scorer / backbone / planner weights (`*.pt`, `*.ckpt`, `*.safetensors`), training data, metric caches, game frames and videos.
- The third-party NAVSIM/ReCogDrive fork itself; this repository only orchestrates the evaluation.
- Internal handoff notes, result ledgers, rebuttal-only numbers, internal absolute paths, credentials, or any conference/review-status wording.

## External prerequisites

You must supply these yourself; the scripts fail fast with a clear message when
one is missing.

1. The NAVSIM-compatible ReCogDrive fork (`RECOGDRIVE_ROOT`), including
   `navsim/planning/script/run_pdm_score_recogdrive.py`.
2. The VLM and planner checkpoints under `MODEL_ROOT` (the wrapper checks
   `ReCogDrive-VLM-{2B,8B}/config.json` and the RL planner checkpoint).
3. `METRIC_CACHE`, `NUPLAN_MAPS_ROOT`, `OPENSCENE_DATA_ROOT`.
4. A Python environment with `navsim`, `torch`, `pandas`, `numpy`, `Pillow`.
5. For the FPS reference rollout: a game VLA checkpoint, the `gamescaling_code`
   package (with `parse_action` and the system prompt), and optionally ViZDoom.

## Key reported deltas

The paper's load-bearing gains, restated as percentages for quick scanning.
No new measurement is introduced here: every value is a restatement of a
number already reported in the paper or on the project page.

* **+31.1 pp** firing rate from keeping the original 3-D mRoPE `(t,h,w)`
  coordinates on deletion, with the selector held fixed.
* **+39.4** closed-loop route completion points (40 paired routes,
  95% CI `[+4.3, +74.6]`), with the driving penalty unchanged.
* **+27% / +45%** end-to-end speedup at 50% / 30% keep
  (`1.27x` / `1.45x`), from one serial H20 round.
* **+27.8%** real-time kills per round (23 vs. 18 over five five-minute
  rounds), a qualitative clip statistic, not a paired significance test.

## Quick start

```bash
cp configs/env.example env.sh      # edit all /path/to/... entries
source env.sh

python -m unittest discover -s tests -v     # CPU selector contract tests
python tools/check_release.py               # pre-push scan
```

NAVSIM paired evaluation (one arm, one shard):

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

Then `python eval/navsim/rc_pair_stats.py --root "$SEAM_REPO_ROOT/results/raw"`
prints `n`, `ΔPDMS`, `se`, 95% CI and agreement against the `np` arm.

FPS reference rollout:

```bash
python eval/fps/game_rollout.py --model "$GAME_MODEL" --episodes 1 --max-steps 20 --out ./fps_out
```

`--prompt` and `--gamescaling-code` fall back to `GAME_PROMPT` and
`GAMESCALING_CODE`. The script is an unpruned reference path, not the
three-game firing driver; `protocol/FPS_BENCHMARK.md` lists the fields that
must be confirmed before reproducing the paper's firing-rate table.

## Evaluation protocol (load-bearing)

- Every comparison is **paired**: same scenario, same prompt/frame, identical
  diffusion noise; the `np` arm runs through the same prune-agent path with
  `keep_ratio=1.0`.
- Pruned sequences are **compacted (strip)**; token values, position ids and the
  attention mask are dropped together, keeping each surviving token's original
  coordinates. Never pad-substitute.
- A 95% interval containing zero is reported as indistinguishable, never as an
  improvement. Efficiency numbers come from one serial round and are not pooled
  across rounds.
- `vlmpruner` and `stprune` are **seam-adapted** reproductions: the published
  methods act inside the LLM decoder; here only their selection rules are
  applied to the projected seam tokens. Label them accordingly in any table.

## Status of the FPS benchmark

`eval/fps/game_rollout.py` is the public reference implementation of the
single-step inference path (transformers `generate`, history frames, action
parsing, ViZDoom execution). It is **not** the final three-game firing-benchmark
driver; that driver and its training/runtime configuration are not released
here. `protocol/FPS_BENCHMARK.md` lists the fields that must be confirmed before
reproducing the paper's firing-rate table.

## License

MIT (see `LICENSE`). Third-party backbones, simulators and evaluation devkits
are not distributed here and remain under their own licenses.
