# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Export a trained MicroDuck walking checkpoint and run closed-loop navigation-readiness checks."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
from pathlib import Path

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils import math as math_utils
from isaaclab.utils import to_dict

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

VELOCITY_TASK = "IsaacContrib-Velocity-Flat-MicroDuck"
NAV_TASK = "IsaacContrib-ObstacleAvoidance-Flat-MicroDuck"

TRACK_CMDS = [
    (0.00, 0.00, 0.00),
    (0.15, 0.00, 0.00),
    (0.20, 0.00, 0.00),
    (0.25, 0.00, 0.00),
    (0.30, 0.00, 0.00),
    (0.35, 0.00, 0.00),
    (0.25, -0.08, 0.00),
    (0.25, +0.08, 0.00),
    (0.20, 0.00, -0.50),
    (0.20, 0.00, +0.50),
    (0.25, 0.00, -0.75),
    (0.25, 0.00, +0.75),
    (0.00, 0.00, -0.50),
    (0.00, 0.00, +0.50),
    (0.00, 0.00, -0.75),
    (0.00, 0.00, +0.75),
]


def _run_export(args):
    cfg, agent_cfg = resolve_task_config(VELOCITY_TASK, args.agent)
    cfg.scene.num_envs = 1
    cfg.sim.physics.collision_cfg.max_triangle_pairs = 500_000
    export_dir = Path(args.export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    with launch_simulation(cfg, args), contextlib.ExitStack() as cleanup:
        raw = gym.make(VELOCITY_TASK, cfg=cfg)
        cleanup.callback(raw.close)
        env = RslRlVecEnvWrapper(raw, clip_actions=agent_cfg.clip_actions)
        runner = OnPolicyRunner(env, to_dict(agent_cfg), log_dir=None, device=agent_cfg.device)
        runner.load(args.checkpoint)
        runner.export_policy_to_jit(path=str(export_dir), filename="policy.pt")
        runner.export_policy_to_onnx(path=str(export_dir), filename="policy.onnx")
    print(f"Exported TorchScript and ONNX policies to: {export_dir}")


def _run_track(args):
    cfg, _ = resolve_task_config(NAV_TASK, "")
    cfg.seed = args.seed
    cfg.scene.num_envs = len(TRACK_CMDS) * args.reps
    cfg.episode_length_s = 20.0
    cfg.actions.joint_pos.policy_path = args.walker
    cfg.events.obstacle_field.params.update(layout="open", layout_weights=None)
    cfg.events.push_robot = None
    cfg.commands.base_velocity.rel_destination_envs = 0.0
    cfg.sim.physics.collision_cfg.max_triangle_pairs = 4_000_000
    cfg.sim.physics.collision_cfg.rigid_contact_max = 200_000

    with launch_simulation(cfg, args), contextlib.ExitStack() as cleanup:
        env = gym.make(NAV_TASK, cfg=cfg)
        cleanup.callback(env.close)
        base = env.unwrapped
        env.reset()
        device, n = base.device, base.num_envs
        vel_cmd = base.command_manager.get_term("base_velocity")
        vel_cmd._update_command = lambda: None
        vel_cmd._resample_command = lambda ids: None
        robot = base.scene["robot"]
        tof = base.scene["head_tof"]

        jnames = robot.joint_names
        l_hy_id = jnames.index("left_hip_yaw")
        r_hy_id = jnames.index("right_hip_yaw")
        l_bl_id = (
            jnames.index("passive_left_hip_yaw_backlash") if "passive_left_hip_yaw_backlash" in jnames else None
        )
        r_bl_id = (
            jnames.index("passive_right_hip_yaw_backlash") if "passive_right_hip_yaw_backlash" in jnames else None
        )

        des_vel = torch.tensor(TRACK_CMDS, device=device, dtype=torch.float32).repeat_interleave(args.reps, dim=0)
        zeros = torch.zeros(n, 3, device=device)
        alive = torch.ones(n, dtype=torch.bool, device=device)
        fell = torch.zeros(n, dtype=torch.bool, device=device)
        vx_s = torch.zeros(n, device=device)
        vy_s = torch.zeros(n, device=device)
        vy_abs_s = torch.zeros(n, device=device)
        vy_sq_s = torch.zeros(n, device=device)
        wz_s = torch.zeros(n, device=device)
        exy_s = torch.zeros(n, device=device)
        l_hy_s = torch.zeros(n, device=device)
        r_hy_s = torch.zeros(n, device=device)
        cnt = torch.zeros(n, device=device)
        tof_rv = torch.zeros(n, 8, device=device)
        tof_c = torch.zeros(n, device=device)

        with torch.inference_mode():
            for step in range(300):
                vel_cmd.vel_command_b[:] = des_vel
                env.step(zeros)
                done = base.termination_manager.dones
                fell |= alive & base.termination_manager.get_term("fell_over")
                alive &= ~done
                if step >= 100:
                    quat = math_utils.yaw_quat(robot.data.root_link_quat_w.torch)
                    vb = math_utils.quat_apply_inverse(quat, robot.data.root_link_lin_vel_w.torch)
                    wz = robot.data.root_link_ang_vel_w.torch[:, 2]
                    vx_s[alive] += vb[alive, 0]
                    vy_s[alive] += vb[alive, 1]
                    vy_abs_s[alive] += vb[alive, 1].abs()
                    vy_sq_s[alive] += vb[alive, 1].square()
                    wz_s[alive] += wz[alive]
                    exy_s[alive] += (vb[alive, :2] - des_vel[alive, :2]).norm(dim=-1)
                    q = robot.data.joint_pos.torch - robot.data.default_joint_pos.torch
                    l_hy = q[:, l_hy_id] + (robot.data.joint_pos.torch[:, l_bl_id] if l_bl_id is not None else 0.0)
                    r_hy = q[:, r_hy_id] + (robot.data.joint_pos.torch[:, r_bl_id] if r_bl_id is not None else 0.0)
                    l_hy_s[alive] += l_hy[alive] * (180.0 / math.pi)
                    r_hy_s[alive] += r_hy[alive] * (180.0 / math.pi)
                    cnt[alive] += 1
                    if step % 5 == 0:
                        obs_t = tof.observation[:, :, :, 0]
                        val = torch.isfinite(obs_t) & (obs_t >= 0.12) & (obs_t <= 4.0)
                        tof_rv[alive] += val[alive].float().mean(dim=2)
                        tof_c[alive] += 1

    rows = []
    max_straight_hy = 0.0
    cruise_waddle = float("nan")
    cruise_exy = float("nan")
    cruise_tof_top3 = float("nan")
    print(f"\n=== WALKER TRACK EVAL ({args.walker}) ===")
    for g, vc in enumerate(TRACK_CMDS):
        sl = slice(g * args.reps, (g + 1) * args.reps)
        ok = cnt[sl] > 50
        fell_pct = fell[sl].float().mean().item() * 100.0
        if not ok.any():
            print(f"des=({vc[0]:4.2f},{vc[1]:+5.2f},{vc[2]:+5.2f}) | ALL FELL")
            rows.append({"cmd": list(vc), "fell_pct": fell_pct})
            continue
        vx = (vx_s[sl][ok] / cnt[sl][ok]).mean().item()
        vy = (vy_s[sl][ok] / cnt[sl][ok]).mean().item()
        vy_abs = (vy_abs_s[sl][ok] / cnt[sl][ok]).mean().item()
        vy_mean_per_env = vy_s[sl][ok] / cnt[sl][ok]
        vy_var = (vy_sq_s[sl][ok] / cnt[sl][ok] - vy_mean_per_env.square()).clamp_min(0.0)
        vy_sd = vy_var.sqrt().mean().item()
        wz = (wz_s[sl][ok] / cnt[sl][ok]).mean().item()
        exy = (exy_s[sl][ok] / cnt[sl][ok]).mean().item()
        l_hy = (l_hy_s[sl][ok] / cnt[sl][ok]).mean().item()
        r_hy = (r_hy_s[sl][ok] / cnt[sl][ok]).mean().item()
        rv = (tof_rv[sl][ok] / tof_c[sl][ok].unsqueeze(-1)).mean(dim=0).cpu().numpy() * 100.0
        if vc[1] == 0.0 and vc[2] == 0.0:
            max_straight_hy = max(max_straight_hy, abs(l_hy), abs(r_hy))
        if vc == (0.25, 0.0, 0.0):
            cruise_waddle = vy_abs
            cruise_exy = exy
            cruise_tof_top3 = float(rv[:3].max())
        entry = {
            "cmd": list(vc),
            "vx": round(vx, 4),
            "vy": round(vy, 4),
            "abs_vy": round(vy_abs, 4),
            "vy_sd": round(vy_sd, 4),
            "wz": round(wz, 4),
            "exy": round(exy, 4),
            "hip_yaw_l_deg": round(l_hy, 2),
            "hip_yaw_r_deg": round(r_hy, 2),
            "tof_val_pct": [round(float(x), 1) for x in rv],
            "fell_pct": round(fell_pct, 1),
        }
        rows.append(entry)
        print(
            f"des=({vc[0]:4.2f},{vc[1]:+5.2f},{vc[2]:+5.2f}) | act=({vx:+.3f},{vy:+.3f},{wz:+.3f}) "
            f"|vy|={vy_abs:.3f} exy={exy:.3f} hy=({l_hy:+5.1f},{r_hy:+5.1f})deg fell={fell_pct:3.0f}%"
        )

    gates = {
        "zero_falls": all(r["fell_pct"] == 0.0 for r in rows),
        "max_straight_hip_yaw_deg_le_8": max_straight_hy <= 8.0,
        "cruise_abs_vy_le_0.055": cruise_waddle <= 0.055,
        "cruise_exy_le_0.075": cruise_exy <= 0.075,
        "cruise_tof_top3_pct_le_5": cruise_tof_top3 <= 5.0,
    }
    report = {
        "walker": args.walker,
        "seed": args.seed,
        "reps": args.reps,
        "summary": {
            "max_straight_hip_yaw_deg": round(max_straight_hy, 2),
            "cruise_abs_vy_m_s": round(cruise_waddle, 4),
            "cruise_exy_m_s": round(cruise_exy, 4),
            "cruise_tof_top3_max_pct": round(cruise_tof_top3, 1),
            "all_gates_passed": all(gates.values()),
        },
        "gates": gates,
        "commands": rows,
    }
    print("\n=== ACCEPTANCE GATES ===")
    print(json.dumps(report["summary"], indent=2))
    print(json.dumps(gates, indent=2))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Saved report to: {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("export", "eval"), required=True)
    parser.add_argument("--checkpoint", help="RSL-RL model_*.pt checkpoint (for --mode export).")
    parser.add_argument("--export-dir", help="Directory for exported policy.pt and policy.onnx.")
    parser.add_argument("--agent", default="rsl_rl_with_symmetry_cfg_entry_point")
    parser.add_argument("--walker", help="Exported TorchScript policy.pt (for --mode eval).")
    parser.add_argument("--out", help="Output JSON report path (for --mode eval).")
    parser.add_argument("--reps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    add_launcher_args(parser)
    args, hydra_args = setup_preset_cli(parser)
    sys.argv = [sys.argv[0]] + hydra_args

    if args.mode == "export":
        if not args.checkpoint or not args.export_dir:
            parser.error("--mode export requires --checkpoint and --export-dir.")
        _run_export(args)
    else:
        if not args.walker:
            parser.error("--mode eval requires --walker.")
        _run_track(args)


if __name__ == "__main__":
    main()
