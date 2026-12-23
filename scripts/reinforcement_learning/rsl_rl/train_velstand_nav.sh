#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Train MicroDuck ToF obstacle avoidance on top of the frozen velstand walker, inside tmux, so the
# run survives a closed terminal. Checkpoints are copied to persistent storage while it trains.
#
#   bash scripts/reinforcement_learning/rsl_rl/train_velstand_nav.sh
#
# The task code is NVIDIA's tutorial unchanged. Besides the walking policy, the slowest requested
# speed differs: velstand often fails to start walking at the tutorial's 0.15 m/s.
# Settings, as variables in front of the command:
#   NUM_ENVS=4096   MAX_ITERS=3000   the tutorial's smaller configuration
#   EPISODE_S=20                     the tutorial's episode length [s]
#   MIN_SPEED=0.2                    slowest requested speed [m/s]; the tutorial uses 0.15
#   SEED=42   SESSION=nav   RUN_NAME=velstand_ep20
#   WALKER=/root/policies/velstand/policy.pt   BACKUP_DIR=/workspace   BACKUP_EVERY=300
#   LOGGER=wandb                     or tensorboard; wandb writes the TensorBoard files too
#   WANDB_PROJECT=microduck-nav      WANDB_MODE=online (offline: keep the wandb files local)
#
# wandb needs one login per machine: uv run --frozen --extra wandb wandb login

set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
SELF="$ROOT/scripts/reinforcement_learning/rsl_rl/$(basename "${BASH_SOURCE[0]}")"
export NUM_ENVS=${NUM_ENVS:-4096} MAX_ITERS=${MAX_ITERS:-3000} EPISODE_S=${EPISODE_S:-20} MIN_SPEED=${MIN_SPEED:-0.2} SEED=${SEED:-42}
export SESSION=${SESSION:-nav} RUN_NAME=${RUN_NAME:-velstand_ep$EPISODE_S}
export WALKER=${WALKER:-/root/policies/velstand/policy.pt} BACKUP_DIR=${BACKUP_DIR:-/workspace} BACKUP_EVERY=${BACKUP_EVERY:-300}
export LOGGER=${LOGGER:-wandb} WANDB_PROJECT=${WANDB_PROJECT:-microduck-nav} WANDB_MODE=${WANDB_MODE:-online}
EXPERIMENT=microduck_obstacle_avoidance_tof_flat_backlash
uv_run=(uv run --frozen)
[ "$LOGGER" != wandb ] || uv_run+=(--extra wandb)
cd "$ROOT"

if [ "${1:-}" != --inside-tmux ]; then
    [ -f "$WALKER" ] || { echo "Walking policy not found: $WALKER"; exit 1; }
    [ -d assets/simready ] || { echo "Obstacle assets missing: $ROOT/assets/simready"; exit 1; }
    [ -d "$BACKUP_DIR" ] || { echo "Backup folder not found: $BACKUP_DIR"; exit 1; }
    if tmux has-session -t "=$SESSION" 2>/dev/null; then
        echo "tmux session '$SESSION' already exists."
        echo "  look at it:  tmux attach -t $SESSION"
        echo "  remove it:   tmux kill-session -t $SESSION   (stops a run that is still training)"
        exit 1
    fi
    if [ "$LOGGER" = wandb ] && [ "$WANDB_MODE" = online ]; then
        # Only a saved login counts: a key in this shell's environment may not reach the tmux session.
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
    # A running tmux server does not pass on new variables, so spell them out.
    variables=()
    for name in NUM_ENVS MAX_ITERS EPISODE_S MIN_SPEED SEED SESSION RUN_NAME WALKER BACKUP_DIR BACKUP_EVERY LOGGER WANDB_PROJECT WANDB_MODE LOG; do
        variables+=("$name=${!name}")
    done
    tmux new-session -d -s "$SESSION" "$(printf '%q ' env "${variables[@]}" bash "$SELF" --inside-tmux)"
    echo "Training started in tmux session '$SESSION': $NUM_ENVS envs, $MAX_ITERS iterations, ${EPISODE_S}s episodes, requests from $MIN_SPEED m/s."
    echo "  watch:        tmux attach -t $SESSION     (leave with Ctrl-b, then d; training continues)"
    echo "  watch log:    tail -f $LOG"
    echo "  stop:         attach, then Ctrl-C"
    echo "  checkpoints:  $BACKUP_DIR/$EXPERIMENT/<time>_$RUN_NAME"
    exit 0
fi

# ---- inside tmux ----
export WANDB_DIR="$ROOT/logs" # git ignores logs/
touch "$LOG"
backup() {
    local run
    run=$(find "logs/rsl_rl/$EXPERIMENT" -mindepth 1 -maxdepth 1 -type d -name "*_$RUN_NAME" -newer "$LOG.start" 2>/dev/null | sort | tail -1)
    [ -n "$run" ] || return 0
    cp "$LOG" "$run/console.log"
    # Object storage does not keep modification times, so compare sizes.
    mkdir -p "$BACKUP_DIR/$EXPERIMENT"
    rsync -r --size-only --inplace "$run" "$BACKUP_DIR/$EXPERIMENT/"
    echo "$BACKUP_DIR/$EXPERIMENT/$(basename "$run")"
}
touch "$LOG.start"
(while sleep "$BACKUP_EVERY"; do backup >/dev/null || echo "[backup] copy failed, will retry" | tee -a "$LOG"; done) &
backup_loop=$!

# The task reserves collision buffers for 16384 environments; scale them with the environment count.
scale=$((NUM_ENVS > 2048 ? NUM_ENVS : 2048))
command=("${uv_run[@]}" isaaclab train
    --task IsaacContrib-ObstacleAvoidance-Flat-MicroDuck --rl_library rsl_rl
    --num_envs "$NUM_ENVS" --max_iterations "$MAX_ITERS" --seed "$SEED"
    --device cuda:0 --visualizer none --run_name "$RUN_NAME"
    --logger "$LOGGER" --log_project_name "$WANDB_PROJECT" presets=backlash
    "env.actions.joint_pos.policy_path=$WALKER"
    "env.episode_length_s=$EPISODE_S"
    "env.commands.base_velocity.forward_min_speed=$MIN_SPEED"
    "env.sim.physics.collision_cfg.max_triangle_pairs=$((320000000 * scale / 16384))"
    "env.sim.physics.collision_cfg.rigid_contact_max=$((16000000 * scale / 16384))")
{
    echo "commit $(git rev-parse --short HEAD), walker $(sha256sum "$WALKER")"
    printf '%q ' "${command[@]}"
    echo
} | tee -a "$LOG"

# Ctrl-C stops the training only; this script goes on to make the final backup.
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
    echo "TRAINING FINISHED" | tee -a "$LOG"
else
    echo "TRAINING FAILED with exit code $status, see $LOG" | tee -a "$LOG"
fi
saved=$(backup) && echo "Saved to: ${saved:-nothing, no run folder was created}" | tee -a "$LOG" || echo "FINAL BACKUP FAILED: copy logs/rsl_rl/$EXPERIMENT by hand"
rm -f "$LOG.start"
trap - INT
exec bash
