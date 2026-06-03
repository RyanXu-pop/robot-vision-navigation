from __future__ import annotations

from pathlib import Path

import numpy as np


COLOR_BGR2GRAY = 6
COLOR_GRAY2BGR = 8
COLOR_RGB2BGR = 4
NORM_MINMAX = 32
INTER_NEAREST = 0


def cvtColor(image, code):
    if code == COLOR_BGR2GRAY:
        if image.ndim == 2:
            return image
        return np.mean(image[:, :, :3], axis=2).astype(image.dtype)
    if code == COLOR_GRAY2BGR:
        if image.ndim == 3:
            return image
        return np.repeat(image[:, :, None], 3, axis=2)
    if code == COLOR_RGB2BGR:
        if image.ndim == 3:
            return image[:, :, ::-1]
        return image
    raise ValueError(f"unsupported color conversion code: {code}")


def Canny(image, threshold1, threshold2):
    gray = image.astype(np.float32)
    gy, gx = np.gradient(gray)
    mag = np.sqrt(gx * gx + gy * gy)
    return (mag > threshold1).astype(np.uint8) * 255


def GaussianBlur(image, ksize, sigmaX):
    return image


def normalize(src, dst=None, alpha=0, beta=255, norm_type=NORM_MINMAX):
    arr = src.astype(np.float32)
    mn = float(np.nanmin(arr)) if arr.size else 0.0
    mx = float(np.nanmax(arr)) if arr.size else 1.0
    if mx - mn < 1e-6:
        return np.full_like(arr, alpha, dtype=np.float32)
    return ((arr - mn) / (mx - mn) * (beta - alpha) + alpha).astype(np.float32)


def resize(image, dsize, interpolation=INTER_NEAREST):
    width, height = dsize
    src_h, src_w = image.shape[:2]
    y_idx = np.clip((np.arange(height) * src_h / max(height, 1)).astype(int), 0, src_h - 1)
    x_idx = np.clip((np.arange(width) * src_w / max(width, 1)).astype(int), 0, src_w - 1)
    return image[y_idx[:, None], x_idx]


def circle(image, center, radius, color, thickness=-1):
    x0, y0 = center
    yy, xx = np.ogrid[: image.shape[0], : image.shape[1]]
    mask = (xx - x0) ** 2 + (yy - y0) ** 2 <= radius * radius
    image[mask] = color
    return image


def line(image, pt1, pt2, color, thickness=1):
    x0, y0 = pt1
    x1, y1 = pt2
    steps = max(abs(x1 - x0), abs(y1 - y0), 1)
    xs = np.linspace(x0, x1, steps + 1).astype(int)
    ys = np.linspace(y0, y1, steps + 1).astype(int)
    for x, y in zip(xs, ys):
        if 0 <= y < image.shape[0] and 0 <= x < image.shape[1]:
            image[max(0, y - thickness + 1): y + thickness, max(0, x - thickness + 1): x + thickness] = color
    return image


def imwrite(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image

        arr = image
        if arr.ndim == 3:
            arr = arr[:, :, ::-1]
        Image.fromarray(arr.astype(np.uint8)).save(path)
    except Exception:
        path.write_bytes(image.astype(np.uint8).tobytes())
    return True
