# FPS reference rollout

`game_rollout.py` is the public, unpruned single-step inference path:

```bash
source env.sh
python eval/fps/game_rollout.py --model "$GAME_MODEL" \
  --prompt "$GAME_PROMPT" --gamescaling-code "$GAMESCALING_CODE" \
  --episodes 1 --max-steps 20 --out ./fps_out
```

`--prompt`, `--gamescaling-code` and `--model` fall back to `GAME_PROMPT`,
`GAMESCALING_CODE` and `GAME_MODEL`. `--scenario`, `--history`, `--ticks` and
the sampling parameters override the documented reference settings. Frames are
saved unless `--no-save-frames` is given; `fps_out/` is ignored by git.

This script is **not** the three-game firing-benchmark driver and does **not**
apply the seam selectors. For the integration contract see
`../../inference/SEAM_HOOK.md`; for the runtime stack, the still-unconfirmed
fields and the wording conflicts see `../../protocol/FPS_BENCHMARK.md`.
