# Robot Vision Navigation

Vision-based indoor robot navigation system with monocular depth perception, visual odometry, global planning, local path tracking, semantic scene understanding, and MQTT-based robot integration demos.

This repository is a public review version prepared for admissions review. It keeps the original source code, tests, maps, smoke-test outputs, and project documents, while excluding private application materials, local virtual environments, cached files, pretrained model weights, and third-party model source trees.

## Highlights

- Monocular depth perception with a virtual bumper for near-field obstacle safety.
- Visual odometry based on image feature matching and depth-assisted motion estimation.
- A* global path planning with obstacle inflation and temporary obstacle support.
- Pure Pursuit local controller for smooth path tracking.
- Semantic map construction for natural-language navigation targets.
- VLM-based scene understanding designed around Qwen/Qwen3-VL usage.
- MQTT demo clients for cloud navigation, BEV planning, and point-cloud analysis.
- Simulation-oriented smoke tests and module-level visual test scripts.

## Architecture

```text
Camera / map input
  -> Perception and depth estimation
  -> Occupancy grid and virtual bumper
  -> Visual odometry pose update
  -> Semantic understanding and target lookup
  -> A* global planning
  -> Pure Pursuit local control
  -> MQTT / robot command output
```

## Repository Layout

```text
.
|-- laptop_brain.py          # Integrated perception, VLM, planning, and control loop
|-- global_planner.py        # A* path planning and map utilities
|-- local_controller.py      # Pure Pursuit path tracking
|-- visual_odometry.py       # Feature-based visual odometry
|-- landmark_position.py     # Landmark and robot-pose geometry
|-- vision_nav/              # Lightweight simulation/navigation package
|-- VLMAgent_test/           # Module tests and visual test scripts
|-- demos/                   # MQTT and UI demos
|-- map/                     # Example map asset
|-- sim_runs_smoke*/         # Smoke-test outputs
`-- docs in Chinese          # Project report, test checklist, model notes
```

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python sim_main.py
```

Some modules require camera hardware, CUDA, or downloaded model checkpoints. The public repository intentionally does not include model weights.

## Model Setup

The original project used Depth-Anything-V2 and Qwen3-VL model assets. Download weights from the official model sources before running the full perception or VLM pipeline.

```powershell
python download_model.py
```

If a model path differs on your machine, update the local configuration or script argument rather than committing downloaded weights.

## Useful Commands

```powershell
python sim_main.py
python demos\bev_planner_demo_ui.py
python demos\cloud_nav_demo_ui.py
python -m pytest VLMAgent_test
```

Several visual tests open OpenCV windows and are intended for local inspection rather than headless CI.

## Public Release Notes

Excluded from this version:

- personal application materials and transcripts
- `.git` history copied from older working folders
- `__pycache__`, local virtual environments, and test caches
- pretrained model weights such as `.safetensors` and `.pth`
- third-party model repositories vendored under local `Model/`
