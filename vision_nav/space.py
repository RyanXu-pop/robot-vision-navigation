from __future__ import annotations

import importlib
import logging
import sys
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .data import SpaceFrame

try:
    import cv2
except Exception:  # pragma: no cover - exercised only when OpenCV is absent
    from . import cv_compat as cv2


class SpaceBackendError(RuntimeError):
    pass


class SpaceReconstructionBackend(ABC):
    name = "base"

    @abstractmethod
    def reconstruct(self, image_bgr: np.ndarray) -> SpaceFrame:
        raise NotImplementedError


def _camera_intrinsics(width: int, height: int, fov_horz_deg: float, fov_vert_deg: float):
    fx = width / (2.0 * np.tan(np.deg2rad(fov_horz_deg) / 2.0))
    fy = height / (2.0 * np.tan(np.deg2rad(fov_vert_deg) / 2.0))
    cx = width / 2.0
    cy = height / 2.0
    return fx, fy, cx, cy


def depth_to_point_map(
    depth_m: np.ndarray,
    fov_horz_deg: float = 70.0,
    fov_vert_deg: float = 60.0,
) -> np.ndarray:
    h, w = depth_m.shape[:2]
    fx, fy, cx, cy = _camera_intrinsics(w, h, fov_horz_deg, fov_vert_deg)
    ys, xs = np.indices((h, w), dtype=np.float32)
    z = np.nan_to_num(depth_m.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    x = (xs - cx) * z / fx
    y = (ys - cy) * z / fy
    return np.stack([x, y, z], axis=-1)


def estimate_normals(point_map: np.ndarray) -> np.ndarray:
    dzdx = np.gradient(point_map[:, :, 2], axis=1)
    dzdy = np.gradient(point_map[:, :, 2], axis=0)
    normal = np.dstack([-dzdx, -dzdy, np.ones_like(dzdx)])
    norm = np.linalg.norm(normal, axis=2, keepdims=True)
    return normal / np.maximum(norm, 1e-6)


def classify_space(
    point_map: np.ndarray,
    depth_m: np.ndarray,
    confidence: np.ndarray,
    min_depth: float = 0.15,
    max_depth: float = 6.0,
    obstacle_close_m: float = 1.0,
):
    valid = (depth_m > min_depth) & (depth_m < max_depth) & (confidence > 0.2)
    h = depth_m.shape[0]
    rows = np.arange(h)[:, None]
    lower_image = rows > int(h * 0.52)

    # A pragmatic first-pass floor/obstacle separation. In model backends with
    # metric normals this can be replaced without changing downstream code.
    floor_mask = valid & lower_image & (depth_m > min_depth)
    obstacle_mask = valid & ((depth_m < obstacle_close_m) | (~lower_image & (depth_m < max_depth * 0.8)))
    return floor_mask.astype(np.uint8), obstacle_mask.astype(np.uint8)


class HeuristicSpaceBackend(SpaceReconstructionBackend):
    """Offline fallback that creates a plausible depth field from one RGB frame.

    This is not a production navigation model. It keeps tests and the simulator
    runnable on machines without MoGe/Depth-Anything installed.
    """

    name = "heuristic"

    def __init__(self, fov_horz_deg: float = 70.0, fov_vert_deg: float = 60.0):
        self.fov_horz_deg = fov_horz_deg
        self.fov_vert_deg = fov_vert_deg

    def reconstruct(self, image_bgr: np.ndarray) -> SpaceFrame:
        if image_bgr is None or image_bgr.size == 0:
            raise SpaceBackendError("empty image")
        h, w = image_bgr.shape[:2]
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
        gray = gray.astype(np.float32) / 255.0
        row = np.linspace(5.0, 0.45, h, dtype=np.float32)[:, None]
        texture_edges = cv2.Canny((gray * 255).astype(np.uint8), 60, 120).astype(np.float32) / 255.0
        depth = np.repeat(row, w, axis=1)
        depth = depth - 0.8 * cv2.GaussianBlur(texture_edges, (7, 7), 0)
        depth = np.clip(depth, 0.25, 6.0).astype(np.float32)
        contrast = float(np.std(gray))
        confidence = np.full((h, w), np.clip(0.35 + contrast, 0.25, 0.75), dtype=np.float32)
        point_map = depth_to_point_map(depth, self.fov_horz_deg, self.fov_vert_deg)
        normals = estimate_normals(point_map)
        floor_mask, obstacle_mask = classify_space(point_map, depth, confidence)
        return SpaceFrame(
            image_shape=tuple(image_bgr.shape),
            depth_m=depth,
            point_map=point_map,
            normal_map=normals,
            confidence=confidence,
            backend=self.name,
            timestamp=time.time(),
            floor_mask=floor_mask,
            obstacle_mask=obstacle_mask,
        )


class DepthAnythingBackend(SpaceReconstructionBackend):
    name = "depth_anything"

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cuda",
        project_root: Optional[Path] = None,
        fov_horz_deg: float = 70.0,
        fov_vert_deg: float = 60.0,
    ):
        self.project_root = Path(project_root or Path(__file__).resolve().parents[1])
        self.model_path = Path(model_path) if model_path else self.project_root / "Model" / "Depth-Anything-V2-main" / "metric_depth" / "depth_anything_v2_metric_hypersim_vits.pth"
        self.device_name = device
        self.fov_horz_deg = fov_horz_deg
        self.fov_vert_deg = fov_vert_deg
        self.model = None
        self.torch = None
        self._load_model()

    def _load_model(self):
        metric_depth_path = self.project_root / "Model" / "Depth-Anything-V2-main" / "metric_depth"
        if not metric_depth_path.exists():
            raise SpaceBackendError(f"Depth-Anything metric_depth path not found: {metric_depth_path}")
        if not self.model_path.exists():
            raise SpaceBackendError(f"Depth-Anything weights not found: {self.model_path}")
        if str(metric_depth_path) not in sys.path:
            sys.path.insert(0, str(metric_depth_path))
        try:
            torch = importlib.import_module("torch")
            dpt = importlib.import_module("depth_anything_v2.dpt")
        except Exception as exc:
            raise SpaceBackendError(f"Depth-Anything import failed: {exc}") from exc

        device = torch.device(self.device_name if self.device_name == "cpu" or torch.cuda.is_available() else "cpu")
        model_configs = {"vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]}}
        model = dpt.DepthAnythingV2(**{**model_configs["vits"], "max_depth": 20})
        checkpoint = torch.load(str(self.model_path), map_location="cpu")
        model.load_state_dict(checkpoint)
        self.model = model.to(device).eval()
        self.device = device
        self.torch = torch

    def reconstruct(self, image_bgr: np.ndarray) -> SpaceFrame:
        if self.model is None or self.torch is None:
            raise SpaceBackendError("Depth-Anything backend is not loaded")
        with self.torch.no_grad():
            depth = self.model.infer_image(image_bgr, input_size=518).astype(np.float32)
        confidence = np.ones_like(depth, dtype=np.float32) * 0.8
        confidence[(depth <= 0.05) | (depth > 12.0)] = 0.1
        point_map = depth_to_point_map(depth, self.fov_horz_deg, self.fov_vert_deg)
        normals = estimate_normals(point_map)
        floor_mask, obstacle_mask = classify_space(point_map, depth, confidence)
        return SpaceFrame(
            image_shape=tuple(image_bgr.shape),
            depth_m=depth,
            point_map=point_map,
            normal_map=normals,
            confidence=confidence,
            backend=self.name,
            timestamp=time.time(),
            floor_mask=floor_mask,
            obstacle_mask=obstacle_mask,
        )


class MoGeBackend(SpaceReconstructionBackend):
    name = "moge"

    def __init__(self):
        # MoGe packaging has changed across releases. Keep this backend strict:
        # if the package is not available, the pipeline falls back cleanly.
        try:
            self.moge = importlib.import_module("moge")
        except Exception as exc:
            raise SpaceBackendError(f"MoGe package is not installed: {exc}") from exc

    def reconstruct(self, image_bgr: np.ndarray) -> SpaceFrame:
        raise SpaceBackendError(
            "MoGe backend is detected but no stable local inference adapter is configured. "
            "Use fallback backend or add the project-specific MoGe model loader here."
        )


class SpaceReconstructionPipeline:
    def __init__(self, primary: SpaceReconstructionBackend, fallbacks: Optional[Sequence[SpaceReconstructionBackend]] = None):
        self.primary = primary
        self.fallbacks = list(fallbacks or [])
        self.last_backend_name = primary.name

    @classmethod
    def from_names(
        cls,
        primary_name: str = "moge",
        fallback_name: str = "depth_anything",
        device: str = "cuda",
        project_root: Optional[Path] = None,
    ) -> "SpaceReconstructionPipeline":
        def create(name: str) -> SpaceReconstructionBackend:
            normalized = (name or "").lower()
            if normalized == "moge":
                return MoGeBackend()
            if normalized == "depth_anything":
                return DepthAnythingBackend(device=device, project_root=project_root)
            if normalized == "heuristic":
                return HeuristicSpaceBackend()
            raise SpaceBackendError(f"unknown space backend: {name}")

        fallbacks = []
        try:
            primary = create(primary_name)
        except Exception as exc:
            logging.warning("Primary space backend %s unavailable: %s", primary_name, exc)
            try:
                primary = create(fallback_name)
            except Exception as fallback_exc:
                logging.warning("Fallback space backend %s unavailable: %s", fallback_name, fallback_exc)
                primary = HeuristicSpaceBackend()
        if primary.name != fallback_name:
            try:
                fallbacks.append(create(fallback_name))
            except Exception as exc:
                logging.info("Optional fallback backend %s unavailable: %s", fallback_name, exc)
        if primary.name != "heuristic" and all(backend.name != "heuristic" for backend in fallbacks):
            fallbacks.append(HeuristicSpaceBackend())
        return cls(primary, fallbacks)

    def reconstruct(self, image_bgr: np.ndarray) -> SpaceFrame:
        errors = []
        for backend in [self.primary, *self.fallbacks]:
            try:
                frame = backend.reconstruct(image_bgr)
                self.last_backend_name = frame.backend
                return frame
            except Exception as exc:
                errors.append(f"{backend.name}: {exc}")
                logging.warning("Space backend failed: %s", errors[-1])
        raise SpaceBackendError("; ".join(errors))
