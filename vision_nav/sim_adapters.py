from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .data import ActionCommand, EpisodeMetrics, Pose2D, SimScenario

try:
    import cv2
except Exception:  # pragma: no cover
    from . import cv_compat as cv2


class SimCameraSource:
    def __init__(self, env: "BaseSimEnvironment"):
        self.env = env

    def get_frame(self) -> np.ndarray:
        return self.env.get_rgb()


class SimActionSink:
    def __init__(self, env: "BaseSimEnvironment"):
        self.env = env

    def execute(self, action: ActionCommand) -> Dict[str, Any]:
        return self.env.step(action)


class SimEvaluator:
    """Evaluation-only access to simulator ground truth."""

    def __init__(self, env: "BaseSimEnvironment"):
        self.env = env
        self.collision_count = 0
        self.path_length = 0.0
        self.prev_pose: Optional[Pose2D] = None

    def reset(self):
        self.collision_count = 0
        self.path_length = 0.0
        self.prev_pose = self.env.get_pose()

    def observe_step(self, step_result: Dict[str, Any]):
        if step_result.get("collided"):
            self.collision_count += 1
        pose = self.env.get_pose()
        if self.prev_pose is not None:
            self.path_length += math.hypot(pose.x - self.prev_pose.x, pose.y - self.prev_pose.y)
        self.prev_pose = pose

    def final_metrics(self, scenario: SimScenario, steps: int, elapsed_sec: float) -> EpisodeMetrics:
        dist = self.env.distance_to_goal()
        return EpisodeMetrics(
            success=self.env.is_goal_reached(),
            collision_count=self.collision_count,
            steps=steps,
            path_length=self.path_length,
            final_distance=dist,
            elapsed_sec=elapsed_sec,
            scene=scenario.scene,
            goal_text=scenario.goal_text,
        )


class BaseSimEnvironment:
    def reset(self, scenario: SimScenario):
        raise NotImplementedError

    def get_rgb(self) -> np.ndarray:
        raise NotImplementedError

    def step(self, action: ActionCommand) -> Dict[str, Any]:
        raise NotImplementedError

    def get_pose(self) -> Pose2D:
        raise NotImplementedError

    def distance_to_goal(self) -> Optional[float]:
        raise NotImplementedError

    def is_goal_reached(self) -> bool:
        raise NotImplementedError

    def close(self):
        pass


class Grid2DSimEnvironment(BaseSimEnvironment):
    """Dependency-free visual simulator for tests and offline development."""

    def __init__(self, width: int = 96, height: int = 96):
        self.width = width
        self.height = height
        self.map = np.zeros((height, width), dtype=np.uint8)
        self.pose = Pose2D(1.5, 1.5, 0.0)
        self.goal = Pose2D(7.5, 7.0, 0.0)
        self.resolution = 0.1
        self.last_collided = False
        self._build_default_map()

    def _build_default_map(self):
        self.map[:, :] = 0
        self.map[0, :] = 1
        self.map[-1, :] = 1
        self.map[:, 0] = 1
        self.map[:, -1] = 1
        self.map[35:60, 45] = 1
        self.map[20, 20:65] = 1
        self.map[70, 30:85] = 1

    def reset(self, scenario: SimScenario):
        self._build_default_map()
        self.pose = scenario.start_pose or Pose2D(1.5, 1.5, 0.0)
        self.goal = Pose2D(7.5, 7.0, 0.0)
        self.last_collided = False

    def _cell(self, x: float, y: float) -> Tuple[int, int]:
        return int(round(x / self.resolution)), int(round(y / self.resolution))

    def _occupied(self, x: float, y: float) -> bool:
        cx, cy = self._cell(x, y)
        if cx < 0 or cy < 0 or cx >= self.width or cy >= self.height:
            return True
        return bool(self.map[cy, cx])

    def get_rgb(self) -> np.ndarray:
        h, w = 240, 320
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:] = (170, 170, 170)
        horizon = int(h * 0.45)
        img[:horizon, :] = (120, 145, 170)
        img[horizon:, :] = (155, 155, 135)
        # Render obstacle bars from simple ray samples.
        for col in range(0, w, 4):
            angle = self.pose.yaw + (col / max(w - 1, 1) - 0.5) * math.radians(70)
            hit_dist = 6.0
            for dist in np.linspace(0.2, 6.0, 80):
                x = self.pose.x + dist * math.cos(angle)
                y = self.pose.y + dist * math.sin(angle)
                if self._occupied(x, y):
                    hit_dist = dist
                    break
            if hit_dist < 6.0:
                bar_h = int(np.clip(180 / max(hit_dist, 0.2), 10, h - horizon))
                y0 = max(horizon, h - bar_h)
                img[y0:, col: col + 4] = (45, 45, 45)
        return img

    def step(self, action: ActionCommand) -> Dict[str, Any]:
        dt = action.duration
        new_yaw = self.pose.yaw + action.w * dt
        new_x = self.pose.x + action.v * dt * math.cos(new_yaw)
        new_y = self.pose.y + action.v * dt * math.sin(new_yaw)
        collided = self._occupied(new_x, new_y)
        if not collided:
            self.pose = Pose2D(new_x, new_y, new_yaw)
        else:
            self.pose.yaw = new_yaw
        self.last_collided = collided
        return {"collided": collided}

    def get_pose(self) -> Pose2D:
        return Pose2D(self.pose.x, self.pose.y, self.pose.yaw)

    def distance_to_goal(self) -> Optional[float]:
        return math.hypot(self.goal.x - self.pose.x, self.goal.y - self.pose.y)

    def is_goal_reached(self) -> bool:
        return (self.distance_to_goal() or float("inf")) < 0.6


class AI2ThorSimEnvironment(BaseSimEnvironment):
    def __init__(self, width: int = 640, height: int = 480, grid_size: float = 0.25):
        try:
            from ai2thor.controller import Controller
        except Exception as exc:
            raise RuntimeError("AI2-THOR is not installed. Install ai2thor or use --sim-backend grid2d.") from exc
        self.Controller = Controller
        self.width = width
        self.height = height
        self.grid_size = grid_size
        self.controller = None
        self.event = None
        self.goal_object_type: Optional[str] = None

    def reset(self, scenario: SimScenario):
        if self.controller is not None:
            self.controller.stop()
        self.controller = self.Controller(
            scene=scenario.scene,
            width=self.width,
            height=self.height,
            gridSize=self.grid_size,
            renderDepthImage=True,
            renderInstanceSegmentation=True,
        )
        self.event = self.controller.step(action="Pass")
        self.goal_object_type = self._goal_object_type(scenario.goal_text)

    @staticmethod
    def _goal_object_type(goal_text: str) -> Optional[str]:
        text = goal_text.lower()
        mapping = {
            "sofa": "Sofa",
            "couch": "Sofa",
            "counter": "CounterTop",
            "table": "DiningTable",
            "bed": "Bed",
            "sink": "Sink",
            "fridge": "Fridge",
            "door": "Door",
        }
        for key, value in mapping.items():
            if key in text:
                return value
        return None

    def get_rgb(self) -> np.ndarray:
        if self.event is None:
            raise RuntimeError("AI2-THOR environment is not reset")
        frame = self.event.frame
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    def step(self, action: ActionCommand) -> Dict[str, Any]:
        if self.controller is None:
            raise RuntimeError("AI2-THOR environment is not reset")
        if action.name == "forward":
            event = self.controller.step(action="MoveAhead")
        elif action.name == "left_arc":
            event = self.controller.step(action="RotateLeft", degrees=15)
        elif action.name == "right_arc":
            event = self.controller.step(action="RotateRight", degrees=15)
        elif action.name == "rotate_left":
            event = self.controller.step(action="RotateLeft", degrees=15)
        elif action.name == "rotate_right":
            event = self.controller.step(action="RotateRight", degrees=15)
        else:
            event = self.controller.step(action="Pass")
        self.event = event
        return {"collided": not bool(event.metadata.get("lastActionSuccess", True))}

    def get_pose(self) -> Pose2D:
        if self.event is None:
            return Pose2D()
        agent = self.event.metadata.get("agent", {})
        pos = agent.get("position", {})
        rot = agent.get("rotation", {})
        return Pose2D(float(pos.get("x", 0.0)), float(pos.get("z", 0.0)), math.radians(float(rot.get("y", 0.0))))

    def _visible_goal_distance(self) -> Optional[float]:
        if self.event is None or not self.goal_object_type:
            return None
        agent = self.event.metadata.get("agent", {}).get("position", {})
        ax, az = float(agent.get("x", 0.0)), float(agent.get("z", 0.0))
        distances = []
        for obj in self.event.metadata.get("objects", []):
            if obj.get("objectType") != self.goal_object_type:
                continue
            pos = obj.get("position", {})
            distances.append(math.hypot(float(pos.get("x", 0.0)) - ax, float(pos.get("z", 0.0)) - az))
        return min(distances) if distances else None

    def distance_to_goal(self) -> Optional[float]:
        return self._visible_goal_distance()

    def is_goal_reached(self) -> bool:
        dist = self.distance_to_goal()
        return dist is not None and dist < 1.0

    def close(self):
        if self.controller is not None:
            self.controller.stop()
            self.controller = None


def make_environment(name: str) -> BaseSimEnvironment:
    if name == "ai2thor":
        return AI2ThorSimEnvironment()
    if name == "grid2d":
        return Grid2DSimEnvironment()
    raise ValueError(f"unknown simulation backend: {name}")


class EpisodeRecorder:
    def __init__(self, root: Path, episode_idx: int):
        self.root = Path(root)
        self.episode_dir = self.root / f"episode_{episode_idx:03d}"
        self.frames_dir = self.episode_dir / "rgb"
        self.depth_dir = self.episode_dir / "depth"
        self.bev_dir = self.episode_dir / "bev"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.depth_dir.mkdir(parents=True, exist_ok=True)
        self.bev_dir.mkdir(parents=True, exist_ok=True)
        self.actions_path = self.episode_dir / "actions.jsonl"

    def record_step(self, step: int, rgb, depth, bev, action: ActionCommand, risks):
        cv2.imwrite(str(self.frames_dir / f"{step:04d}.jpg"), rgb)
        if depth is not None:
            depth_norm = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            cv2.imwrite(str(self.depth_dir / f"{step:04d}.png"), depth_norm)
        if bev is not None:
            cv2.imwrite(str(self.bev_dir / f"{step:04d}.png"), bev)
        payload = {
            "step": step,
            "action": action.__dict__,
            "risks": [risk.to_dict() for risk in risks],
        }
        with open(self.actions_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def record_metrics(self, metrics: EpisodeMetrics):
        with open(self.episode_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics.to_dict(), f, indent=2, ensure_ascii=False)
