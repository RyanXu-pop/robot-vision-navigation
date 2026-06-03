from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import numpy as np

from .data import Pose2D, SpaceFrame

try:
    import cv2
except Exception:  # pragma: no cover
    from . import cv_compat as cv2


@dataclass
class Landmark:
    label: str
    x: float
    y: float
    confidence: float
    last_seen: float


class VisualWorldModel:
    """Episode-local visual world map.

    Occupancy values:
      0.0 = free, 1.0 = obstacle, 0.5 = unknown.
    """

    def __init__(self, size_m: float = 20.0, resolution: float = 0.1):
        self.size_m = size_m
        self.resolution = resolution
        self.grid_size = int(round(size_m / resolution))
        self.origin = np.array([size_m / 2.0, size_m / 2.0], dtype=np.float32)
        self.occupancy = np.full((self.grid_size, self.grid_size), 0.5, dtype=np.float32)
        self.confidence = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        self.height = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        self.last_seen = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        self.landmarks: Dict[str, Landmark] = {}
        self.pose_graph = []

    def reset(self):
        self.__init__(self.size_m, self.resolution)

    def world_to_cell(self, x: float, y: float) -> Optional[Tuple[int, int]]:
        cx = int(round((x + self.origin[0]) / self.resolution))
        cy = int(round((y + self.origin[1]) / self.resolution))
        if 0 <= cx < self.grid_size and 0 <= cy < self.grid_size:
            return cx, cy
        return None

    def cell_to_world(self, cx: int, cy: int) -> Tuple[float, float]:
        return cx * self.resolution - self.origin[0], cy * self.resolution - self.origin[1]

    def _mark_cell(self, x: float, y: float, occupancy: float, confidence_delta: float, height: float = 0.0):
        cell = self.world_to_cell(x, y)
        if cell is None:
            return
        cx, cy = cell
        old_conf = self.confidence[cy, cx]
        new_conf = np.clip(old_conf + confidence_delta, 0.0, 1.0)
        if new_conf <= 1e-6:
            return
        blend = confidence_delta / max(new_conf, 1e-6)
        self.occupancy[cy, cx] = (1.0 - blend) * self.occupancy[cy, cx] + blend * occupancy
        self.confidence[cy, cx] = new_conf
        self.height[cy, cx] = max(self.height[cy, cx], height)
        self.last_seen[cy, cx] = time.time()

    def update_pose(self, pose: Pose2D):
        self.pose_graph.append((time.time(), pose.x, pose.y, pose.yaw))

    def update_from_space(self, frame: SpaceFrame, pose: Pose2D, max_range_m: float = 6.0, stride: int = 8):
        self.update_pose(pose)
        point_map = frame.point_map
        depth = frame.depth_m
        obstacle_mask = frame.obstacle_mask if frame.obstacle_mask is not None else np.zeros_like(depth, dtype=np.uint8)
        floor_mask = frame.floor_mask if frame.floor_mask is not None else np.zeros_like(depth, dtype=np.uint8)
        h, w = depth.shape[:2]
        cos_yaw = math.cos(pose.yaw)
        sin_yaw = math.sin(pose.yaw)

        for v in range(0, h, stride):
            for u in range(0, w, stride):
                z = float(point_map[v, u, 2])
                if not np.isfinite(z) or z <= 0.1 or z > max_range_m:
                    continue
                x_cam = float(point_map[v, u, 0])
                x_world = pose.x + z * cos_yaw - x_cam * sin_yaw
                y_world = pose.y + z * sin_yaw + x_cam * cos_yaw
                conf = float(np.clip(frame.confidence[v, u], 0.0, 1.0)) * 0.08
                if obstacle_mask[v, u]:
                    self._mark_cell(x_world, y_world, 1.0, conf, height=0.5)
                elif floor_mask[v, u]:
                    self._mark_cell(x_world, y_world, 0.0, conf * 0.75, height=0.0)

    def occupancy_at(self, x: float, y: float) -> float:
        cell = self.world_to_cell(x, y)
        if cell is None:
            return 0.8
        cx, cy = cell
        conf = self.confidence[cy, cx]
        if conf < 0.05:
            return 0.5
        return float(self.occupancy[cy, cx])

    def unknown_at(self, x: float, y: float) -> bool:
        cell = self.world_to_cell(x, y)
        if cell is None:
            return True
        cx, cy = cell
        return bool(self.confidence[cy, cx] < 0.05)

    def nearest_landmark(self, labels: Iterable[str]) -> Optional[Landmark]:
        labels = {label.lower() for label in labels}
        candidates = [lm for key, lm in self.landmarks.items() if key.lower() in labels or lm.label.lower() in labels]
        if not candidates:
            return None
        return max(candidates, key=lambda lm: lm.confidence)

    def add_landmark(self, label: str, x: float, y: float, confidence: float = 0.5):
        key = label.lower()
        existing = self.landmarks.get(key)
        now = time.time()
        if existing is None:
            self.landmarks[key] = Landmark(label=label, x=x, y=y, confidence=confidence, last_seen=now)
            return
        total = existing.confidence + confidence
        existing.x = (existing.x * existing.confidence + x * confidence) / max(total, 1e-6)
        existing.y = (existing.y * existing.confidence + y * confidence) / max(total, 1e-6)
        existing.confidence = min(1.0, total)
        existing.last_seen = now

    def debug_bev(self, pose: Optional[Pose2D] = None, scale: int = 3) -> np.ndarray:
        known = self.confidence > 0.05
        img = np.full(self.occupancy.shape, 127, dtype=np.uint8)
        img[known & (self.occupancy < 0.35)] = 230
        img[known & (self.occupancy > 0.65)] = 20
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if pose is not None:
            cell = self.world_to_cell(pose.x, pose.y)
            if cell is not None:
                cx, cy = cell
                cv2.circle(bgr, (cx, cy), 3, (0, 0, 255), -1)
                end = (int(cx + 10 * math.cos(pose.yaw)), int(cy + 10 * math.sin(pose.yaw)))
                cv2.line(bgr, (cx, cy), end, (0, 0, 255), 1)
        for lm in self.landmarks.values():
            cell = self.world_to_cell(lm.x, lm.y)
            if cell:
                cv2.circle(bgr, cell, 3, (255, 0, 0), -1)
        return cv2.resize(bgr, (self.grid_size * scale, self.grid_size * scale), interpolation=cv2.INTER_NEAREST)
