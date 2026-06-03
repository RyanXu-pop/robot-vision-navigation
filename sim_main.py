#!/usr/bin/env python
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from vision_nav.data import Pose2D, SimScenario
from vision_nav.simulator import VisionNavSim


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pure-vision navigation simulator")
    parser.add_argument("--scene", default="FloorPlan1", help="AI2-THOR scene name or grid2d label")
    parser.add_argument("--goal", default="go to the sofa", help="natural language navigation goal")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--record-dir", default="sim_runs")
    parser.add_argument("--sim-backend", choices=["ai2thor", "grid2d"], default="ai2thor")
    parser.add_argument("--space-backend", default="moge")
    parser.add_argument("--fallback-space-backend", default="depth_anything")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--start-x", type=float, default=None)
    parser.add_argument("--start-y", type=float, default=None)
    parser.add_argument("--start-yaw", type=float, default=None)
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    start_pose = None
    if args.start_x is not None or args.start_y is not None or args.start_yaw is not None:
        start_pose = Pose2D(args.start_x or 0.0, args.start_y or 0.0, args.start_yaw or 0.0)
    scenario = SimScenario(
        scene=args.scene,
        goal_text=args.goal,
        start_pose=start_pose,
        max_steps=args.max_steps,
    )
    sim = VisionNavSim(
        sim_backend=args.sim_backend,
        space_backend=args.space_backend,
        fallback_space_backend=args.fallback_space_backend,
        record_dir=Path(args.record_dir),
        device=args.device,
        debug=args.debug,
    )
    metrics = sim.run(scenario, args.episodes)
    for idx, item in enumerate(metrics):
        print(
            f"episode={idx} success={item.success} collisions={item.collision_count} "
            f"steps={item.steps} final_distance={item.final_distance}"
        )
    print(f"summary written to {Path(args.record_dir) / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
