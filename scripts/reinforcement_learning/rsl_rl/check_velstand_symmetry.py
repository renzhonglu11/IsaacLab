# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Measure actor reflection errors and paired trajectories in an ideal-sensor diagnostic."""

from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils import to_dict
from isaaclab.utils.math import euler_xyz_from_quat

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.contrib.microduck_obstacle.mdp.geometry import obstacle_geometry
from isaaclab_tasks.contrib.microduck_obstacle.mdp.symmetry import compute_symmetric_states
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

TASK = "IsaacContrib-ObstacleAvoidance-Flat-MicroDuck"


def configure_pairs(cfg, args):
    """Match requests and remove independent perturbations for the reflection control."""
    cfg.seed = args.seed
    cfg.scene.num_envs = 2 * args.pairs
    cfg.episode_length_s = 40.0
    cfg.actions.joint_pos.policy_path = args.walker
    cfg.commands.base_velocity.forward_min_speed = args.speed
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, args.speed)
    cfg.events.obstacle_field.params.update(layout=args.layout, layout_weights=None, mirror_pairs=True)
    cfg.events.reset_base.params["pose_range"] = {}
    for name in (
        "foot_friction",
        "encoder_bias",
        "mass_inertia",
        "randomize_com",
        "randomize_head_com",
        "randomize_joint_friction",
        "randomize_armature",
        "push_robot",
    ):
        setattr(cfg.events, name, None)
    for group in (cfg.observations.policy, cfg.actions.joint_pos.low_level_observations):
        group.enable_corruption = False
        group.imu.params.update(max_angle_deg=0.0, min_lag=0, max_lag=0)
    cfg.scene.head_tof.randomization.enabled = False
    scale = max(cfg.scene.num_envs, 2048)
    cfg.sim.physics.collision_cfg.max_triangle_pairs = 320_000_000 * scale // 16384
    cfg.sim.physics.collision_cfg.rigid_contact_max = 16_000_000 * scale // 16384


def check_scene(env, origin):
    """Fail before scoring if first-episode goals or obstacle poses do not reflect."""
    cmd = env.command_manager.get_term("base_velocity")
    centers, rotations, _, _ = obstacle_geometry(env)
    heading = euler_xyz_from_quat(env.scene["robot"].data.root_link_quat_w.torch)[2]
    yaw = euler_xyz_from_quat(rotations.flatten(0, 1))[2].reshape(centers.shape[:2]) - heading[:, None]
    for xy in (centers[..., :2] - origin[:, None], cmd.destination_w[:, None, :2] - origin[:, None]):
        x, y = xy.unbind(-1)
        local = torch.stack(
            (
                x * heading.cos()[:, None] + y * heading.sin()[:, None],
                y * heading.cos()[:, None] - x * heading.sin()[:, None],
            ),
            dim=-1,
        )
        torch.testing.assert_close(local[1::2], local[::2] * xy.new_tensor([1, -1]), atol=5e-4, rtol=0)
    torch.testing.assert_close(yaw[1::2].sin(), -yaw[::2].sin(), atol=5e-4, rtol=0)
    torch.testing.assert_close(yaw[1::2].cos(), yaw[::2].cos(), atol=5e-4, rtol=0)
    torch.testing.assert_close(cmd.destination_speed[1::2], cmd.destination_speed[::2])
    return heading


@torch.inference_mode()
def measure(wrapped, policy, steps):
    """Separate the actor's exact input reflection test from independently simulated pairs."""
    wrapped.reset()
    obs = wrapped.get_observations()
    env = wrapped.unwrapped
    size = env.num_envs
    robot = env.scene["robot"].data
    origin = robot.root_link_pos_w.torch[:, :2].clone()
    heading = check_scene(env, origin)
    alive = torch.ones(size // 2, dtype=torch.bool, device=env.device)
    samples = torch.zeros_like(alive, dtype=torch.long)
    signs = origin.new_tensor([1, -1, -1])
    totals = torch.zeros(12, device=env.device, dtype=torch.float64)
    for _ in range(steps):
        mirrored, _ = compute_symmetric_states(env, obs=obs)
        reflected = mirrored[size:]
        actions = policy(obs)
        # Exact reflection uses the same observation history and the same actor normalizer.
        error = (policy(reflected) - actions * signs).abs()
        actor_mae = 0.5 * (error[::2] + error[1::2])
        paired_mae = (actions[1::2] - actions[::2] * signs).abs()
        obs_error = (obs["policy"][1::2] - reflected["policy"][::2]).abs().mean(dim=-1)
        tof_error = (obs["tof"][1::2] - reflected["tof"][::2]).abs().mean(dim=-1)
        obs, _, done, _ = wrapped.step(actions)
        # Auto-reset has already replaced the terminal pose and command.
        alive &= ~(done[::2].bool() | done[1::2].bool())
        sent = env.action_manager.get_term("joint_pos").velocity_commands
        sent_error = (sent[1::2] - sent[::2] * signs).abs()
        offset = robot.root_link_pos_w.torch[:, :2] - origin
        lateral = offset[:, 1] * heading.cos() - offset[:, 0] * heading.sin()
        drift = (lateral[::2] + lateral[1::2]).abs()
        sample = torch.cat(
            (actor_mae, paired_mae, sent_error, obs_error[:, None], tof_error[:, None], drift[:, None]), dim=-1
        )
        totals += torch.where(alive[:, None], sample, 0.0).sum(dim=0)
        samples += alive
    count = int(samples.sum())
    if not count or not torch.isfinite(totals).all():
        raise RuntimeError("Mirror check needs finite steps with both members alive.")
    mean = (totals / count).tolist()
    return {
        "paired_steps": count,
        "pairs_alive_at_end": int(alive.sum()),
        "actor_mirror_mae": mean[:3],
        "paired_action_mae": mean[3:6],
        "paired_command_mae": mean[6:9],
        "paired_proprioception_mae": mean[9],
        "paired_tof_features_mae": mean[10],
        "paired_lateral_error_m": mean[11],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walker", required=True)
    parser.add_argument("--checkpoint", required=True, help="Navigation model_*.pt or 'none' for zero residuals.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--speed", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--layout", choices=("open", "scattered", "barrier", "corner", "passage", "blocked"), default="scattered"
    )
    add_launcher_args(parser)
    args, overrides = setup_preset_cli(parser)
    if args.pairs < 1 or args.steps < 1 or not 0.2 <= args.speed <= 0.35:
        parser.error("Use positive pairs and steps, and a cruise speed between 0.2 and 0.35 m/s.")
    cfg, agent = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=["presets=backlash", *overrides])
    configure_pairs(cfg, args)
    with launch_simulation(cfg, args), contextlib.ExitStack() as cleanup:
        raw = gym.make(TASK, cfg=cfg)
        cleanup.callback(raw.close)
        wrapped = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
        if args.checkpoint == "none":

            def policy(obs):
                return obs["policy"].new_zeros((obs.batch_size[0], 3))

        else:
            runner = OnPolicyRunner(wrapped, to_dict(agent), log_dir=None, device=raw.unwrapped.device)
            runner.load(args.checkpoint, map_location=raw.unwrapped.device)
            policy = runner.get_inference_policy(device=raw.unwrapped.device)
        result = measure(wrapped, policy, args.steps)
    report = {
        "ideal_sensor_diagnostic": True,
        "checkpoint": args.checkpoint,
        "walker": args.walker,
        "seed": args.seed,
        "pairs": args.pairs,
        "steps": args.steps,
        "layout": args.layout,
        "speed_m_s": args.speed,
        **result,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
