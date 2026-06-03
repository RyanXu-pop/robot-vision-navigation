from __future__ import annotations

import math
from typing import Dict, List, Optional

from .data import ActionCommand, ActionRisk, Pose2D, SemanticGoal
from .world_model import VisualWorldModel


GOAL_ALIASES: Dict[str, List[str]] = {
    "sofa": ["sofa", "couch", "沙发"],
    "door": ["door", "doorway", "门", "门口"],
    "counter": ["counter", "kitchen counter", "柜台", "台面"],
    "table": ["table", "desk", "桌子"],
    "bed": ["bed", "床"],
    "sink": ["sink", "水槽"],
    "fridge": ["fridge", "refrigerator", "冰箱"],
    "hallway": ["hallway", "corridor", "走廊"],
}


class SemanticNavigator:
    def __init__(self, goal_text: str):
        self.goal = self.parse_goal(goal_text)
        self._explore_turn_bias = 1.0

    @staticmethod
    def parse_goal(goal_text: str) -> SemanticGoal:
        lowered = goal_text.lower()
        labels = []
        for canonical, aliases in GOAL_ALIASES.items():
            if any(alias.lower() in lowered for alias in aliases):
                labels.append(canonical)
        if not labels:
            labels = [token for token in lowered.replace("/", " ").split() if len(token) > 2][:3] or ["target"]
        constraints = []
        if any(word in lowered for word in ["near", "靠近", "旁边"]):
            constraints.append("near")
        return SemanticGoal(raw_text=goal_text, target_labels=labels, spatial_constraints=constraints)

    def update_goal_from_world(self, world: VisualWorldModel) -> SemanticGoal:
        landmark = world.nearest_landmark(self.goal.target_labels)
        if landmark is None:
            self.goal.status = "searching"
            self.goal.target_pose = None
        else:
            self.goal.status = "tracking"
            self.goal.target_pose = Pose2D(landmark.x, landmark.y, 0.0)
        return self.goal

    def score_action(self, action: ActionCommand, pose: Pose2D, risk: ActionRisk, world: VisualWorldModel) -> float:
        if not risk.is_safe:
            return -10.0 - risk.collision_probability
        goal = self.update_goal_from_world(world)
        progress_score = 0.0
        if goal.target_pose is not None:
            desired = math.atan2(goal.target_pose.y - pose.y, goal.target_pose.x - pose.x)
            heading_error = math.atan2(math.sin(desired - pose.yaw), math.cos(desired - pose.yaw))
            next_heading = pose.yaw + action.w * action.duration
            next_error = math.atan2(math.sin(desired - next_heading), math.cos(desired - next_heading))
            progress_score = abs(heading_error) - abs(next_error)
            if action.v > 0:
                progress_score += 0.2
        else:
            # Exploration mode: prefer safe forward movement and periodic scanning.
            if action.name == "forward":
                progress_score = 0.4
            elif action.name in {"left_arc", "right_arc"}:
                progress_score = 0.25
            elif action.name in {"rotate_left", "rotate_right"}:
                progress_score = 0.1
        return progress_score - 1.5 * risk.collision_probability - 0.5 * risk.unknown_risk

    def choose_action(self, risks: List[ActionRisk], pose: Pose2D, world: VisualWorldModel) -> ActionCommand:
        if not risks:
            return ActionCommand("stop", 0.0, 0.0)
        ranked = sorted(risks, key=lambda item: self.score_action(item.action, pose, item, world), reverse=True)
        best = ranked[0]
        if not best.is_safe:
            safe_stop = next((risk for risk in risks if risk.action.name == "stop"), None)
            return safe_stop.action if safe_stop else ActionCommand("stop", 0.0, 0.0)
        return best.action

