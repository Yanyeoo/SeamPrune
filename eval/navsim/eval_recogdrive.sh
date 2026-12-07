#!/usr/bin/env bash
# Low-level NAVSIM PDMS scorer wrapper. All external paths come from env.sh.
# Do not edit this script while it is running (bash reads scripts incrementally).
set -u
SIZE=${SIZE:-8b}
GPUS=${GPUS:-"0 1 2 3 4 5 6 7"}
TAG=${TAG:-rc${SIZE}_np}
MAX_SCENES=${MAX_SCENES:-}
EXTRA=${EXTRA:-}
TIMEOUT=${TIMEOUT:-43200}
PORT=${PORT:-$((29500 + RANDOM % 1000))}

for v in SEAM_REPO_ROOT RECOGDRIVE_ROOT MODEL_ROOT PY METRIC_CACHE NUPLAN_MAPS_ROOT OPENSCENE_DATA_ROOT NAVSIM_EXP_ROOT; do
  [[ -n "${!v:-}" ]] || { echo "[FATAL] missing env: $v (source configs/env.example)"; exit 1; }
done

if [[ "$SIZE" == "8b" ]]; then
  VLM="$MODEL_ROOT/ReCogDrive-VLM-8B"
  CKPT="$MODEL_ROOT/ReCogDrive-8B-RL/ReCogDrive_Diffusion_Planner_8B_RL.ckpt"
  VLMSIZE=large
else
  VLM="$MODEL_ROOT/ReCogDrive-VLM-2B"
  CKPT="$MODEL_ROOT/ReCogDrive-2B-RL/ReCogDrive_Diffusion_Planner_2B_RL.ckpt"
  VLMSIZE=small
fi
for f in "$VLM/config.json" "$CKPT" "$METRIC_CACHE" "$RECOGDRIVE_ROOT/navsim/planning/script/run_pdm_score_recogdrive.py"; do
  [[ -e "$f" ]] || { echo "[FATAL] missing $f"; exit 1; }
done

export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NUPLAN_MAPS_ROOT
export OPENSCENE_DATA_ROOT
export NAVSIM_DEVKIT_ROOT="$RECOGDRIVE_ROOT"
export NAVSIM_EXP_ROOT
export NVIDIA_TF32_OVERRIDE=0
export HYDRA_FULL_ERROR=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$RECOGDRIVE_ROOT:${PYTHONPATH:-}"
export PATH="$(dirname "$PY"):$PATH"

LOGDIR="$SEAM_REPO_ROOT/logs/$TAG"
OUT="$SEAM_REPO_ROOT/results/raw/$TAG"
mkdir -p "$LOGDIR" "$OUT" "$NAVSIM_EXP_ROOT"
G=($GPUS); NG=${#G[@]}
CUDA=$(echo "$GPUS" | tr ' ' ',')

args=(
  train_test_split=${SPLIT:-navtest}
  metric_cache_path="$METRIC_CACHE"
  sensor_blobs_path="$OPENSCENE_DATA_ROOT/sensor_blobs/test/openscene-v1.1/sensor_blobs/test"
  agent=recogdrive_agent
  agent.checkpoint_path="'$CKPT'"
  agent.vlm_path="'$VLM'"
  agent.cam_type=single
  agent.grpo=False
  agent.cache_hidden_state=False
  agent.vlm_type=internvl
  agent.dit_type=small
  agent.vlm_size=$VLMSIZE
  agent.sampling_method=ddim
  worker=sequential
  experiment_name=$TAG
)
[[ -n "$MAX_SCENES" ]] && args+=(train_test_split.scene_filter.max_scenes=$MAX_SCENES)
[[ -n "$EXTRA" ]] && args+=($EXTRA)

echo "[$(date +%F' '%T)] START $TAG size=$SIZE gpus=[$GPUS] max_scenes=${MAX_SCENES:-all}"
cd "$RECOGDRIVE_ROOT" || exit 1
if [[ "$NG" -eq 1 ]]; then
  CUDA_VISIBLE_DEVICES=$CUDA RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=$PORT \
    timeout --signal=TERM --kill-after=5m "$TIMEOUT" "$PY" \
    navsim/planning/script/run_pdm_score_recogdrive.py "${args[@]}" > "$LOGDIR/run.log" 2>&1
else
  CUDA_VISIBLE_DEVICES=$CUDA timeout --signal=TERM --kill-after=5m "$TIMEOUT" \
    "$PY" -m torch.distributed.run --nproc_per_node=$NG --master_port=$PORT \
    navsim/planning/script/run_pdm_score_recogdrive.py "${args[@]}" > "$LOGDIR/run.log" 2>&1
fi
rc=$?
found=$(ls -t "$NAVSIM_EXP_ROOT/$TAG"/*/*.csv 2>/dev/null | head -1)
if [[ -n "$found" ]]; then
  cp -a "$found" "$OUT/${TAG}.csv"
  echo "[$(date +%F' '%T)] CSV OK $TAG rc=$rc -> $OUT/${TAG}.csv"
  "$PY" - "$OUT/${TAG}.csv" <<'EOF'
import sys, pandas as pd
d = pd.read_csv(sys.argv[1]); d = d[d.token != "average"]
v = d[d.valid.astype(str) == "True"]
cols = [c for c in ["no_at_fault_collisions", "drivable_area_compliance",
                     "time_to_collision_within_bound", "comfort", "ego_progress", "score"] if c in v]
print(f"n={len(d)} valid={len(v)}", {c: round(float(v[c].mean()), 4) for c in cols})
EOF
else
  echo "[$(date +%F' '%T)] NO CSV $TAG rc=$rc (see $LOGDIR/run.log)"
fi
