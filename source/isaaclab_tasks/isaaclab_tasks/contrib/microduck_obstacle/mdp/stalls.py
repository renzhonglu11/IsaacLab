# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Training-only diagnosis of persistent lack of progress toward the episode goal."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, RewardTermCfg

from .geometry import obstacle_clearances
from .rewards import obstacle_approach_risk

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class NavigationStallResponse(ManagerTermBase):
    """Track stalls at control rate before auto-reset. The default response is zero.

    Progress is measured against a distance milestone that only moves closer to
    the goal. After a stall, require a larger improvement to clear it. A safe
    recovery can earn at most one bonus per episode, revoked on later failure.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._command = env.command_manager.get_term("base_velocity")
        self._reference = torch.full((env.num_envs,), torch.inf, device=env.device)
        self._steps = torch.zeros_like(self._reference, dtype=torch.long)
        self._paid = torch.zeros_like(self._reference, dtype=torch.bool)
        # CommandTerm.reset logs and clears these after the reward manager resets.
        for key in (
            "stall_episode",
            "stall_count",
            "stall_near_stop_s",
            "stall_command_stop_s",
            "stall_walker_stop_s",
            "stall_low_speed_s",
            "stall_moving_s",
            "stall_recoveries",
            "stall_recovery_total_s",
        ):
            self._command.metrics[key] = torch.zeros_like(self._reference)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        # The command manager samples the next goal after this hook.
        self._reference[ids] = torch.inf
        self._steps[ids] = 0
        self._paid[ids] = False

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        stall_seconds: float = 3.0,
        progress_m: float = 0.05,
        recovery_m: float = 0.10,
        recovery_bonus: float = 0.0,
    ) -> torch.Tensor:
        if not all(math.isfinite(x) for x in (stall_seconds, progress_m, recovery_m, recovery_bonus)):
            raise ValueError("Stall parameters must be finite.")
        if stall_seconds <= 0 or not 0 < progress_m <= recovery_m or recovery_bonus < 0:
            raise ValueError("Use positive stall windows, ordered progress distances and nonnegative weights.")
        command = self._command
        walker = env.action_manager.get_term("joint_pos")
        robot = env.scene["robot"].data
        distance = (command.destination_w[:, :2] - robot.root_link_pos_w.torch[:, :2]).norm(dim=-1)
        failed = env.termination_manager.terminated | env.termination_manager.get_term("field_boundary")
        failed |= ~torch.isfinite(distance)
        request = command.command[:, :2].norm(dim=-1)
        active = command.is_destination_env & ~command.destination_reached & ~failed & ~walker.sensor_stop
        active &= request >= 0.05
        arrived = distance <= command.cfg.destination_tolerance
        window = math.ceil(stall_seconds / env.step_dt)
        stalled = self._steps >= window
        gain = self._reference - distance
        first = ~torch.isfinite(self._reference)
        advanced = ~first & (gain >= torch.where(stalled, recovery_m, progress_m))
        recovered = active & stalled & (advanced | arrived)
        metrics = command.metrics
        metrics["stall_recoveries"] += recovered.float()
        metrics["stall_recovery_total_s"] += recovered * (self._steps - window + 1) * env.step_dt
        self._reference = torch.where(active & (advanced | first), distance, self._reference)
        self._steps = torch.where(active & ~advanced & ~arrived, self._steps + 1, 0)
        stuck = self._steps >= window
        metrics["stall_count"] += (self._steps == window).float()
        metrics["stall_episode"].masked_fill_(stuck, 1.0)

        # Mutually exclusive durations after confirmation. A stop close to a prop
        # may be intentional. Classify it separately before attributing a cause.
        speed = robot.root_link_lin_vel_w.torch[:, :2].norm(dim=-1)
        applied = walker.velocity_commands[:, :2].norm(dim=-1)
        near = obstacle_clearances(env).amin(dim=-1) < 0.25
        stopped = speed < 0.05
        metrics["stall_near_stop_s"] += (stuck & stopped & near) * env.step_dt
        metrics["stall_command_stop_s"] += (stuck & stopped & ~near & (applied < 0.05)) * env.step_dt
        metrics["stall_walker_stop_s"] += (stuck & stopped & ~near & (applied >= 0.05)) * env.step_dt
        metrics["stall_low_speed_s"] += (stuck & ~stopped & (speed < 0.15)) * env.step_dt
        metrics["stall_moving_s"] += (stuck & (speed >= 0.15)) * env.step_dt

        if recovery_bonus:
            risk = obstacle_approach_risk(env, safety_distance=0.2)
            event = recovered & ~self._paid & ~near & (risk == 0)
            revoke = self._paid & failed
            self._paid = (self._paid | event) & ~revoke
            return (event.float() - revoke.float()) * (recovery_bonus / env.step_dt)
        return torch.zeros_like(distance)
