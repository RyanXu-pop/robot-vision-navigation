from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class Pose2D:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0


@dataclass
class ActionCommand:
    name: str
    v: float
    w: float
    duration: float = 0.25


@dataclass
class ActionRisk:
    action: ActionCommand
    collision_probability: float
    min_clearance: float
    time_to_collision: Optional[float]
    unknown_risk: float
    is_safe: bool

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["action"] = asdict(self.action)
        return data


@dataclass
class SemanticGoal:
    raw_text: str
    target_labels: List[str]
    spatial_constraints: List[str] = field(default_factory=list)
    status: str = "searching"
    target_pose: Optional[Pose2D] = None


@dataclass
class SimScenario:
    scene: str
    goal_text: str
    start_pose: Optional[Pose2D] = None
    max_steps: int = 300


@dataclass
class EpisodeMetrics:
    success: bool
    collision_count: int
    steps: int
    path_length: float
    final_distance: Optional[float]
    elapsed_sec: float
    scene: str
    goal_text: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SpaceFrame:
    image_shape: Tuple[int, int, int]
    depth_m: np.ndarray
    point_map: np.ndarray
    normal_map: Optional[np.ndarray]
    confidence: np.ndarray
    backend: str
    timestamp: float
    floor_mask: Optional[np.ndarray] = None
    obstacle_mask: Optional[np.ndarray] = None


@dataclass
class WorldCell:
    occupancy: float = 0.5
    height: float = 0.0
    confidence: float = 0.0
    semantic_labels: Dict[str, float] = field(default_factory=dict)
    last_seen: float = 0.0

