from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import List, Optional

from .collision import CollisionRiskEstimator, default_candidate_actions
from .data import EpisodeMetrics, Pose2D, SimScenario
from .semantic import SemanticNavigator
from .sim_adapters import EpisodeRecorder, SimActionSink, SimCameraSource, SimEvaluator, make_environment
from .space import SpaceReconstructionPipeline
from .world_model import VisualWorldModel


class VisionNavSim:
    def __init__(
        self,
        sim_backend: str,
        space_backend: str,
        fallback_space_backend: str,
        record_dir: Path,
        device: str = "cuda",
        debug: bool = False,
    ):
        self.env = make_environment(sim_backend)
        self.camera = SimCameraSource(self.env)
        self.action_sink = SimActionSink(self.env)
        self.evaluator = SimEvaluator(self.env)
        self.space = SpaceReconstructionPipeline.from_names(space_backend, fallback_space_backend, device=device)
        self.record_dir = Path(record_dir)
        self.debug = debug

    def run_episode(self, scenario: SimScenario, episode_idx: int = 0) -> EpisodeMetrics:
        self.env.reset(scenario)
        self.evaluator.reset()
        world = VisualWorldModel()
        navigator = SemanticNavigator(scenario.goal_text)
        risk_estimator = CollisionRiskEstimator()
        actions = default_candidate_actions()
        recorder = EpisodeRecorder(self.record_dir, episode_idx)
        nav_pose = scenario.start_pose or Pose2D()
        start_time = time.time()

        for step in range(scenario.max_steps):
            rgb = self.camera.get_frame()
            space_frame = self.space.reconstruct(rgb)
            world.update_from_space(space_frame, nav_pose)
            risks = risk_estimator.evaluate(space_frame, world, nav_pose, actions)
            action = navigator.choose_action(risks, nav_pose, world)
            bev = world.debug_bev(nav_pose)
            recorder.record_step(step, rgb, space_frame.depth_m, bev, action, risks)

            result = self.action_sink.execute(action)
            self.evaluator.observe_step(result)

            # Navigation state must not read simulator GT. This is command-based
            # dead reckoning until the VO module is wired into this simulator.
            nav_pose = risk_estimator._integrate(nav_pose, action, action.duration)

            if result.get("collided"):
                logging.info("Simulator collision at step %s", step)
            if self.env.is_goal_reached():
                break

        elapsed = time.time() - start_time
        metrics = self.evaluator.final_metrics(scenario, step + 1, elapsed)
        recorder.record_metrics(metrics)
        return metrics

    def run(self, scenario: SimScenario, episodes: int) -> List[EpisodeMetrics]:
        self.record_dir.mkdir(parents=True, exist_ok=True)
        metrics = []
        try:
            for idx in range(episodes):
                metrics.append(self.run_episode(scenario, idx))
        finally:
            self.env.close()
        summary = {
            "episodes": [item.to_dict() for item in metrics],
            "success_rate": sum(1 for item in metrics if item.success) / max(len(metrics), 1),
            "collision_rate": sum(1 for item in metrics if item.collision_count > 0) / max(len(metrics), 1),
            "avg_steps": sum(item.steps for item in metrics) / max(len(metrics), 1),
        }
        with open(self.record_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        return metrics

