#!/usr/bin/env bash
# Single-arm seam-pruning evaluation entry point.
#   SIZE=8b GPUS="0" TAG=demo_ot50 SPLIT=navtest_rc6_sh0 \
#     KR=0.5 SEL=otprune PAD=strip bash eval_rc_prune.sh
set -u
KR=${KR:-0.5}
SEL=${SEL:-random}
SEED=${SEED:-0}
PAD=${PAD:-strip}
MERGE=${MERGE:-none}
ADAPTER=${ADAPTER:-}
ALAYER=${ALAYER:-12}
UP=${UP:-}
UMODE=${UMODE:-single}
export EXTRA="agent=recogdrive_prune_agent agent.keep_ratio=$KR agent.selector=$SEL agent.prune_seed=$SEED agent.pad_mode=$PAD agent.merge_mode=$MERGE agent.merge_target=${MERGE_TARGET:-0.2} agent.adapter_ckpt='$ADAPTER' agent.attn_layer=$ALAYER agent.fusion_mid=${FUSION_MID:-0.6}"
[[ -n "$UP" ]] && export EXTRA="$EXTRA agent.uniprune_ckpt='$UP' agent.uniprune_mode=$UMODE"
exec bash "$(dirname "$0")/eval_recogdrive.sh"
