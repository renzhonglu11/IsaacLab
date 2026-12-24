#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Train a non-toe-out, smooth, symmetric MicroDuck flat walking policy with gearbox backlash
# inside tmux, periodically back up checkpoints, and automatically export (policy.pt + policy.onnx)
# and run closed-loop navigation-readiness acceptance checks on completion.
#
#   bash scripts/reinforcement_learning/rsl_rl/train_microduck_walk_aligned.sh
#
# Common overrides:
#   NUM_ENVS=4096   MAX_ITERS=8000   SEED=42
#   SESSION=walk_aligned   RUN_NAME=aligned_feet_sym_8k
#   LOGGER=wandb           WANDB_PROJECT=microduck-nav   WANDB_MODE=online
#   BACKUP_DIR=/workspace  BACKUP_EVERY=300
#   HIP_YAW_WEIGHT=-3.0    (overrides the aligned_feet preset weight if set)

set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
SELF="$ROOT/scripts/reinforcement_learning/rsl_rl/$(basename "${BASH_SOURCE[0]}")"
export NUM_ENVS=${NUM_ENVS:-4096}
export MAX_ITERS=${MAX_ITERS:-8000}
export SEED=${SEED:-42}
export SESSION=${SESSION:-walk_aligned}
export RUN_NAME=${RUN_NAME:-aligned_feet_sym}
export BACKUP_DIR=${BACKUP_DIR:-/workspace}
export BACKUP_EVERY=${BACKUP_EVERY:-300}
export LOGGER=${LOGGER:-wandb}
export WANDB_PROJECT=${WANDB_PROJECT:-microduck-nav}
export WANDB_MODE=${WANDB_MODE:-online}
export HIP_YAW_WEIGHT=${HIP_YAW_WEIGHT:-}

TASK=IsaacContrib-Velocity-Flat-MicroDuck
AGENT=rsl_rl_with_symmetry_cfg_entry_point
PRESETS=backlash,aligned_feet
EXPERIMENT=microduck_velocity_flat_backlash_symmetry
uv_run=(uv run --frozen)
[ "$LOGGER" != wandb ] || uv_run+=(--extra wandb)
cd "$ROOT"

if [ "${1:-}" != --inside-tmux ]; then
    [ -d "$BACKUP_DIR" ] || { echo "Backup folder not found: $BACKUP_DIR"; exit 1; }
    if tmux has-session -t "=$SESSION" 2>/dev/null; then
        echo "tmux session '$SESSION' already exists."
        echo "  look at it:  tmux attach -t $SESSION"
        echo "  remove it:   tmux kill-session -t $SESSION"
        exit 1
    fi
    if [ "$LOGGER" = wandb ] && [ "$WANDB_MODE" = online ]; then
        account=$(env -u WANDB_API_KEY "${uv_run[@]}" python -c '
import sys, wandb
sys.exit("no saved login") if wandb.api.api_key is None else print(wandb.Api(timeout=30).viewer.username)
' 2>/dev/null) || {
            echo "wandb is not logged in, or its server did not accept the login. Log in once, then start again:"
            echo "  cd $ROOT && ${uv_run[*]} wandb login"
            echo "To train without wandb, put LOGGER=tensorboard in front of the start command."
            exit 1
        }
        echo "wandb: logged in as $account, project '$WANDB_PROJECT'."
    fi
    export LOG="$ROOT/logs/${RUN_NAME}_$(date +%Y-%m-%d_%H-%M-%S).log"
    mkdir -p logs
    variables=()
    for name in NUM_ENVS MAX_ITERS SEED SESSION RUN_NAME BACKUP_DIR BACKUP_EVERY LOGGER WANDB_PROJECT WANDB_MODE HIP_YAW_WEIGHT LOG; do
        variables+=("$name=${!name}")
    done
    tmux new-session -d -s "$SESSION" "$(printf '%q ' env "${variables[@]}" bash "$SELF" --inside-tmux)"
    echo "Training aligned-feet MicroDuck walker in tmux session '$SESSION': $NUM_ENVS envs, $MAX_ITERS iterations."
    echo "  watch:        tmux attach -t $SESSION     (leave with Ctrl-b, then d; training continues)"
    echo "  watch log:    tail -f $LOG"
    echo "  stop:         attach, then Ctrl-C"
    echo "  checkpoints:  $BACKUP_DIR/$EXPERIMENT/<time>_$RUN_NAME"
    exit 0
fi

# ---- inside tmux ----
export WANDB_DIR="$ROOT/logs"
touch "$LOG"
find_run_dir() {
    find "logs/rsl_rl/$EXPERIMENT" -mindepth 1 -maxdepth 1 -type d -name "*_$RUN_NAME" -newer "$LOG.start" 2>/dev/null | sort | tail -1
}
backup() {
    local run
    run=$(find_run_dir)
    [ -n "$run" ] || return 0
    cp "$LOG" "$run/console.log" || return 1
    python3 - "$run" "$BACKUP_DIR/$EXPERIMENT" <<'PY' || return 1
import shutil
import sys
from pathlib import Path

source, destination = map(Path, sys.argv[1:])
for path in source.rglob("*"):
    if not path.is_file():
        continue
    target = destination / source.name / path.relative_to(source)
    if target.exists() and target.stat().st_size == path.stat().st_size:
        continue
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, target)
print(destination / source.name)
PY
}
touch "$LOG.start"
(while sleep "$BACKUP_EVERY"; do backup >/dev/null || echo "[backup] copy failed, will retry" | tee -a "$LOG"; done) &
backup_loop=$!

command=(
    "${uv_run[@]}" isaaclab train
    --task "$TASK" --rl_library rsl_rl --agent "$AGENT"
    --num_envs "$NUM_ENVS" --max_iterations "$MAX_ITERS" --seed "$SEED"
    --device cuda:0 --visualizer none --run_name "$RUN_NAME"
    --logger "$LOGGER" --log_project_name "$WANDB_PROJECT"
    "presets=$PRESETS"
)
if [ -n "$HIP_YAW_WEIGHT" ]; then
    command+=("env.rewards.hip_yaw_alignment.weight=$HIP_YAW_WEIGHT")
fi
{
    echo "commit $(git rev-parse --short HEAD), presets=$PRESETS, agent=$AGENT"
    printf '%q ' "${command[@]}"
    echo
} | tee -a "$LOG"

stopped=
trap 'stopped=1' INT
set +e
"${command[@]}" 2>&1 | tee -i -a "$LOG"
status=${PIPESTATUS[0]}
kill "$backup_loop" 2>/dev/null
wait "$backup_loop" 2>/dev/null

if [ -n "$stopped" ]; then
    echo "TRAINING STOPPED by Ctrl-C before it finished" | tee -a "$LOG"
elif [ "$status" = 0 ]; then
    echo "TRAINING FINISHED — starting automatic export and acceptance evaluation" | tee -a "$LOG"
    run_dir=$(find_run_dir)
    if [ -n "$run_dir" ]; then
        latest_ckpt=$(ls -1v "$run_dir"/model_*.pt 2>/dev/null | tail -1 || true)
        if [ -n "$latest_ckpt" ]; then
            export_dir="$run_dir/exported"
            echo "Exporting $latest_ckpt -> $export_dir" | tee -a "$LOG"
            "${uv_run[@]}" python scripts/reinforcement_learning/rsl_rl/eval_microduck_walker.py \
                --mode export --device cuda:0 --visualizer none --agent "$AGENT" \
                --checkpoint "$latest_ckpt" --export-dir "$export_dir" \
                "presets=$PRESETS" 2>&1 | tee -a "$LOG"
            if [ -f "$export_dir/policy.pt" ]; then
                echo "Running closed-loop walker acceptance evaluation..." | tee -a "$LOG"
                "${uv_run[@]}" python scripts/reinforcement_learning/rsl_rl/eval_microduck_walker.py \
                    --mode eval --device cuda:0 --visualizer none \
                    --walker "$export_dir/policy.pt" --out "$run_dir/walker_eval.json" \
                    presets=backlash 2>&1 | tee -a "$LOG"
            fi
        fi
    fi
else
    echo "TRAINING FAILED with exit code $status, see $LOG" | tee -a "$LOG"
fi

saved=$(backup) && echo "Saved to: ${saved:-nothing, no run folder was created}" | tee -a "$LOG" || echo "FINAL BACKUP FAILED: copy logs/rsl_rl/$EXPERIMENT by hand"
if [ -n "${saved:-}" ] && [ -f "$saved/exported/policy.pt" ]; then
    echo "Next step (obstacle avoidance with aligned walker):" | tee -a "$LOG"
    echo "  WALKER=$saved/exported/policy.pt REWARD_VERSION=v1 EPISODE_S=20 MIN_SPEED=0.15 NUM_ENVS=8192 MAX_ITERS=1200 bash scripts/reinforcement_learning/rsl_rl/train_velstand_nav.sh" | tee -a "$LOG"
fi
rm -f "$LOG.start"
trap - INT
exec bash
