from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import MeasurementResult
from .realsense_camera import FrameBundle


@dataclass
class SceneClouds:
    """Облака точек для визуализации (координаты в мм)."""

    scene_points: np.ndarray
    object_points: np.ndarray
    table_points: np.ndarray
    object_colors_bgr: np.ndarray
    plane_normal: np.ndarray
    plane_point: np.ndarray


def sample_colors_bgr(points: np.ndarray, frame: FrameBundle, stride_hint: int = 2) -> np.ndarray:
    """Берёт цвета RGB для 3D-точек по intrinsics."""
    color = frame.color
    h, w = color.shape[:2]
    fx, fy = frame.intrinsics.fx, frame.intrinsics.fy
    ppx, ppy = frame.intrinsics.ppx, frame.intrinsics.ppy
    z = np.clip(points[:, 2], 1e-3, None)
    u = (points[:, 0] * fx / z + ppx).astype(np.int32)
    v = (points[:, 1] * fy / z + ppy).astype(np.int32)
    valid = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    colors = np.full((points.shape[0], 3), 180, dtype=np.uint8)
    colors[valid] = color[v[valid], u[valid]]
    return colors


def bbox_corners_mm(result: MeasurementResult) -> np.ndarray | None:
    """8 углов bounding box в системе стола → приближённо в координатах камеры."""
    if not result.ok or result.dimensions is None or not result.debug:
        return None
    normal = np.asarray(result.debug["plane_normal"], dtype=np.float64)
    origin = np.asarray(result.debug["plane_point"], dtype=np.float64)
    z_axis = normal / np.linalg.norm(normal)
    ref = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(ref, z_axis)) > 0.95:
        ref = np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(ref, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)

    # Без точного центра объекта строим бокс вокруг plane_point — лучше через object centroid из debug.
    center = np.asarray(result.debug.get("object_center", origin), dtype=np.float64)
    w, l, h = result.dimensions.as_tuple()
    xs = np.array([-w / 2, w / 2])
    ys = np.array([-l / 2, l / 2])
    zs = np.array([0.0, h])
    corners = []
    for x in xs:
        for y in ys:
            for z in zs:
                corners.append(center + x * x_axis + y * y_axis + z * z_axis)
    return np.asarray(corners, dtype=np.float64)
