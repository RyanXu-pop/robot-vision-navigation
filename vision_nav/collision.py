from __future__ import annotations

import math
from typing import List, Optional

import numpy as np

from .data import ActionCommand, ActionRisk, Pose2D, SpaceFrame
from .world_model import VisualWorldModel


def default_candidate_actions() -> List[ActionCommand]:
    return [
        ActionCommand("forward", 0.12, 0.0, 0.25),
        ActionCommand("left_arc", 0.08, 0.45, 0.25),
        ActionCommand("right_arc", 0.08, -0.45, 0.25),
        ActionCommand("rotate_left", 0.0, 0.45, 0.25),
        ActionCommand("rotate_right", 0.0, -0.45, 0.25),
        ActionCommand("stop", 0.0, 0.0, 0.25),
    ]


class CollisionRiskEstimator:
    def __init__(
        self,
        robot_width: float = 0.4,
        safe_clearance: float = 0.25,
        horizon_sec: float = 2.0,
        step_sec: float = 0.2,
        unknown_is_risky: bool = True,
    ):
        self.robot_width = robot_width
        self.robot_radius = robot_width / 2.0
        self.safe_clearance = safe_clearance
        self.horizon_sec = horizon_sec
        self.step_sec = step_sec
        self.unknown_is_risky = unknown_is_risky

    @staticmethod
    def _integrate(pose: Pose2D, action: ActionCommand, dt: float) -> Pose2D:
        if abs(action.w) < 1e-6:
            return Pose2D(
                pose.x + action.v * dt * math.cos(pose.yaw),
                pose.y + action.v * dt * math.sin(pose.yaw),
                pose.yaw,
            )
        radius = action.v / action.w if abs(action.w) > 1e-6 else 0.0
        next_yaw = pose.yaw + action.w * dt
        return Pose2D(
            pose.x + radius * (math.sin(next_yaw) - math.sin(pose.yaw)),
            pose.y - radius * (math.cos(next_yaw) - math.cos(pose.yaw)),
            next_yaw,
        )

    def _local_min_depth(self, frame: SpaceFrame) -> float:
        depth = frame.depth_m
        h, w = depth.shape[:2]
        roi = depth[int(h * 0.45):, int(w * 0.35): int(w * 0.65)]
        valid = roi[(roi > 0.05) & np.isfinite(roi)]
        if valid.size == 0:
            return 0.0
        return float(np.percentile(valid, 10))

    def evaluate_action(self, frame: SpaceFrame, world: VisualWorldModel, pose: Pose2D, action: ActionCommand) -> ActionRisk:
        if action.name == "stop":
            return ActionRisk(action, 0.0, float("inf"), None, 0.0, True)

        steps = max(1, int(self.horizon_sec / self.step_sec))
        sim_pose = Pose2D(pose.x, pose.y, pose.yaw)
        min_clearance = float("inf")
        first_collision_time: Optional[float] = None
        unknown_hits = 0
        obstacle_hits = 0

        for idx in range(1, steps + 1):
            sim_pose = self._integrate(sim_pose, action, self.step_sec)
            occ = world.occupancy_at(sim_pose.x, sim_pose.y)
            unknown = world.unknown_at(sim_pose.x, sim_pose.y)
            if unknown:
                unknown_hits += 1
            if occ > 0.65:
                obstacle_hits += 1
                if first_collision_time is None:
                    first_collision_time = idx * self.step_sec
                clearance = 0.0
            else:
                clearance = (1.0 - occ) * 0.8
            min_clearance = min(min_clearance, clearance)

        local_depth = self._local_min_depth(frame)
        if action.v > 0.01 and local_depth > 0.0:
            min_clearance = min(min_clearance, max(0.0, local_depth - self.robot_radius))
            ttc = max(0.0, (local_depth - self.robot_radius) / max(action.v, 1e-6))
            if local_depth < self.safe_clearance + self.robot_radius and first_collision_time is None:
                first_collision_time = ttc
                obstacle_hits += 1

        unknown_risk = unknown_hits / steps
        obstacle_risk = obstacle_hits / steps
        clearance_risk = max(0.0, (self.safe_clearance - min_clearance) / max(self.safe_clearance, 1e-6))
        collision_probability = float(np.clip(0.65 * obstacle_risk + 0.25 * clearance_risk + 0.35 * unknown_risk, 0.0, 1.0))
        if not self.unknown_is_risky:
            collision_probability = float(np.clip(collision_probability - 0.25 * unknown_risk, 0.0, 1.0))
        is_safe = collision_probability < 0.45 and min_clearance >= self.safe_clearance
        return ActionRisk(action, collision_probability, min_clearance, first_collision_time, unknown_risk, is_safe)

    def evaluate(self, frame: SpaceFrame, world: VisualWorldModel, pose: Pose2D, actions: List[ActionCommand]) -> List[ActionRisk]:
        return [self.evaluate_action(frame, world, pose, action) for action in actions]

