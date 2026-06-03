import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from vision_nav.collision import CollisionRiskEstimator, default_candidate_actions
from vision_nav.data import Pose2D, SimScenario
from vision_nav.simulator import VisionNavSim
from vision_nav.space import HeuristicSpaceBackend, SpaceReconstructionPipeline
from vision_nav.world_model import VisualWorldModel


def test_rgb_frame_enters_space_backend():
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    image[80:, :] = 180
    frame = HeuristicSpaceBackend().reconstruct(image)
    assert frame.depth_m.shape == (120, 160)
    assert frame.point_map.shape == (120, 160, 3)
    assert frame.backend == "heuristic"


def test_pipeline_falls_back_to_heuristic_when_models_missing():
    pipeline = SpaceReconstructionPipeline.from_names("missing_backend", "also_missing")
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    frame = pipeline.reconstruct(image)
    assert frame.backend == "heuristic"


def test_collision_risk_ranks_forward_wall_as_risky():
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    frame = HeuristicSpaceBackend().reconstruct(image)
    world = VisualWorldModel(size_m=6.0, resolution=0.1)
    pose = Pose2D(0.0, 0.0, 0.0)
    for y in np.linspace(-0.3, 0.3, 7):
        world._mark_cell(0.35, y, 1.0, 1.0, 0.5)
    estimator = CollisionRiskEstimator(horizon_sec=1.0, step_sec=0.2)
    risks = estimator.evaluate(frame, world, pose, default_candidate_actions())
    by_name = {risk.action.name: risk for risk in risks}
    assert by_name["forward"].collision_probability > by_name["stop"].collision_probability
    assert by_name["stop"].is_safe


def test_grid2d_episode_writes_metrics(tmp_path):
    sim = VisionNavSim(
        sim_backend="grid2d",
        space_backend="heuristic",
        fallback_space_backend="heuristic",
        record_dir=tmp_path,
        device="cpu",
    )
    scenario = SimScenario(scene="grid2d", goal_text="go to the sofa", max_steps=3)
    metrics = sim.run(scenario, episodes=1)
    assert len(metrics) == 1
    summary_path = tmp_path / "summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert "success_rate" in summary
