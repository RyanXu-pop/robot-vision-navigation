# Vision Navigation Simulator

This is the first implementation of the pure-vision navigation loop:

```text
natural language goal -> RGB frame -> space reconstruction -> visual world map
-> action collision risk -> simulator action -> next RGB frame
```

The navigation stack is intentionally separated from simulator ground truth. AI2-THOR
metadata is used by the evaluator only, not by the policy.

## Quick smoke test without external simulator

```bash
python nav_project/sim_main.py ^
  --sim-backend grid2d ^
  --space-backend heuristic ^
  --fallback-space-backend heuristic ^
  --episodes 1 ^
  --max-steps 20 ^
  --record-dir nav_project/sim_runs_grid2d ^
  --device cpu
```

## AI2-THOR run

Install AI2-THOR in the active Python environment first:

```bash
pip install ai2thor
```

Then run:

```bash
python nav_project/sim_main.py ^
  --sim-backend ai2thor ^
  --scene FloorPlan1 ^
  --goal "go to the sofa" ^
  --space-backend moge ^
  --fallback-space-backend depth_anything ^
  --episodes 1 ^
  --max-steps 300 ^
  --record-dir nav_project/sim_runs
```

If MoGe or Depth-Anything is unavailable, the stack falls back to the built-in
heuristic backend so the simulator and logging path still work.

## Outputs

Each episode writes:

- RGB frames
- predicted depth visualizations
- BEV world-map snapshots
- action/risk logs
- per-episode metrics

The run summary is saved as `summary.json` under the selected record directory.
