#!/usr/bin/env bash
# Fixed-noise paired wave: {size} x {arm} x 6 shards, one process per GPU slot.
# Idempotent: an existing CSV is skipped. Do not edit while running.
set -u
for v in SEAM_REPO_ROOT PY; do
  [[ -n "${!v:-}" ]] || { echo "[FATAL] missing env: $v (source configs/env.example)"; exit 1; }
done
GPUS=(${GPUSET:-0 1 2 3 4 5 6 7}); SLOTS=${SLOTS:-1}
SIZES=${SIZES:-"8b"}
if [[ -n "${ARMSPEC:-}" ]]; then
  IFS=" " read -r -a ARMS <<< "$ARMSPEC"
else
  ARMS=("np|1.0|random|official|12"
        "dp50|0.5|divprune|strip|12"
        "ot50|0.5|otprune|strip|12"
        "vlm50|0.5|vlmpruner|strip|12"
        "st50|0.5|stprune|strip|12")
fi
NSH=6
LOCK=/tmp/wave_${WAVE:-rc_pair}.lock
if [[ -e $LOCK ]] && kill -0 "$(cat $LOCK)" 2>/dev/null; then echo "[FATAL] running"; exit 1; fi
echo $$ > "$LOCK"; trap 'rm -f "$LOCK"' EXIT

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-8}
mkdir -p "$SEAM_REPO_ROOT/logs"

JOBS=()
for sz in $SIZES; do for a in "${ARMS[@]}"; do for sh in $(seq 0 $((NSH-1))); do JOBS+=("$sz|$a|$sh"); done; done; done
NSLOT=$(( ${#GPUS[@]} * SLOTS ))
log(){ echo "[$(date +%m-%d\ %T)] $*"; }
log "jobs=${#JOBS[@]} slots=$NSLOT"

declare -A PID
port=30100
for job in "${JOBS[@]}"; do
  IFS='|' read -r sz name kr sel pad al sh <<< "$job"
  tag="rcp_${sz}_${name}_sh${sh}"
  [[ -f "$SEAM_REPO_ROOT/results/raw/$tag/$tag.csv" ]] && { log "SKIP $tag"; continue; }
  while :; do
    for s in $(seq 0 $((NSLOT-1))); do
      p=${PID[$s]:-}; if [[ -z "$p" ]] || ! kill -0 "$p" 2>/dev/null; then free=$s; break 2; fi
    done; sleep 20
  done
  g=${GPUS[$(( free % ${#GPUS[@]} ))]}; port=$((port+1))
  ( SIZE=$sz GPUS="$g" TAG=$tag SPLIT=navtest_rc6_sh$sh PORT=$port KR=$kr SEL=$sel PAD=$pad ALAYER=$al \
      bash "$SEAM_REPO_ROOT/eval/navsim/eval_rc_prune.sh" > "$SEAM_REPO_ROOT/logs/$tag.driver.log" 2>&1 ) &
  PID[$free]=$!
  log "GPU$g slot$free START $tag (kr=$kr sel=$sel)"
  sleep 60
done
wait
log "all jobs done"
[[ -n "${AFTER:-}" ]] && bash -c "$AFTER"
"$PY" "$SEAM_REPO_ROOT/eval/navsim/rc_pair_stats.py" --root "$SEAM_REPO_ROOT/results/raw"
