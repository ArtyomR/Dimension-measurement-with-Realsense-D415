from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .clouds import SceneClouds, bbox_corners_mm, sample_colors_bgr
from .models import MeasurementResult
from .realsense_camera import FrameBundle


def _project_isometric(points: np.ndarray, size: int = 480, margin: float = 0.08) -> tuple[np.ndarray, np.ndarray]:
    """Изометрическая проекция точек XYZ (мм) в пиксели изображения size×size."""
    if points.size == 0:
        return np.zeros((0, 2), dtype=np.int32), np.ones(3)

    # Поворот: вид сверху-сбоку
    yaw = np.deg2rad(35)
    pitch = np.deg2rad(55)
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rot_x = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    rotated = points @ rot_y.T @ rot_x.T

    xy = rotated[:, [0, 1]]
    mins = xy.min(axis=0)
    maxs = xy.max(axis=0)
    span = np.maximum(maxs - mins, 1.0)
    scale = (1.0 - 2 * margin) * size / float(span.max())
    offset = (size - scale * span) / 2.0 - scale * mins
    pix = (xy * scale + offset).astype(np.int32)
    pix[:, 1] = size - 1 - pix[:, 1]
    return pix, np.array([scale, offset[0], offset[1]])


def render_pointcloud_view(
    clouds: Optional[SceneClouds],
    result: MeasurementResult,
    size: int = 480,
) -> np.ndarray:
    """Рендер 3D-облака в 2D-картинку (изометрия) для окна OpenCV."""
    canvas = np.full((size, size, 3), 28, dtype=np.uint8)
    cv2.putText(canvas, "3D point cloud", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 1)

    if clouds is None or clouds.object_points.shape[0] == 0:
        cv2.putText(canvas, "no object cloud", (14, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 80, 255), 1)
        return canvas

    # Стол (серый) + объект (цвет с камеры)
    table = clouds.table_points
    if table.shape[0] > 4000:
        step = max(1, table.shape[0] // 4000)
        table = table[::step]
    obj = clouds.object_points
    colors = clouds.object_colors_bgr
    if obj.shape[0] > 12000:
        idx = np.linspace(0, obj.shape[0] - 1, 12000).astype(np.int32)
        obj = obj[idx]
        colors = colors[idx]

    if table.size:
        table_pix, _ = _project_isometric(table, size=size)
        for p in table_pix[::2]:
            x, y = int(p[0]), int(p[1])
            if 0 <= x < size and 0 <= y < size:
                canvas[y, x] = (70, 70, 70)

    obj_pix, _ = _project_isometric(obj, size=size)
    order = np.argsort(obj[:, 2])  # дальние сначала
    for i in order:
        p = obj_pix[i]
        x, y = int(p[0]), int(p[1])
        if 0 <= x < size and 0 <= y < size:
            bgr = tuple(int(c) for c in colors[i])
            cv2.circle(canvas, (x, y), 1, bgr, -1)

    corners = bbox_corners_mm(result)
    if corners is not None:
        corner_pix, _ = _project_isometric(corners, size=size)
        # рёбра куба: индексы 0..7 = x,y,z биты
        edges = [
            (0, 1), (2, 3), (4, 5), (6, 7),
            (0, 2), (1, 3), (4, 6), (5, 7),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        for a, b in edges:
            pa, pb = corner_pix[a], corner_pix[b]
            cv2.line(canvas, tuple(pa), tuple(pb), (40, 220, 40), 1)

    if result.ok and result.dimensions:
        d = result.dimensions
        label = f"{d.width_mm:.0f} x {d.length_mm:.0f} x {d.height_mm:.0f} mm"
        cv2.putText(canvas, label, (14, size - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 255, 180), 1)

    return canvas


def render_depth_colormap(frame: FrameBundle, height: int = 480) -> np.ndarray:
    depth = frame.depth_mm.astype(np.float32)
    valid = depth > 0
    vis = np.zeros(depth.shape, dtype=np.uint8)
    if valid.any():
        vals = depth[valid]
        dmin = float(np.percentile(vals, 2))
        dmax = float(np.percentile(vals, 98))
        if dmax - dmin < 20.0:
            dmin = float(vals.min())
            dmax = float(vals.max())
        if dmax <= dmin:
            dmax = dmin + 1.0
        norm = np.clip((depth - dmin) / (dmax - dmin), 0, 1)
        vis = (norm * 255).astype(np.uint8)
        vis[~valid] = 0
    colored = cv2.applyColorMap(vis, cv2.COLORMAP_TURBO)
    colored[~valid] = (20, 20, 20)
    cv2.putText(colored, "Depth", (14, colored.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)
    h, w = colored.shape[:2]
    new_w = int(w * (height / h))
    return cv2.resize(colored, (new_w, height))


def build_preview_image(
    frame: FrameBundle,
    result: MeasurementResult,
    clouds: Optional[SceneClouds] = None,
) -> np.ndarray:
    """Склеивает RGB + depth + 3D в одну страницу просмотра."""
    rgb = frame.color.copy()
    if result.ok and result.dimensions:
        d = result.dimensions
        text = f"W:{d.width_mm} L:{d.length_mm} H:{d.height_mm} mm"
        color = (0, 200, 0)
    else:
        text = result.message or result.status.value
        color = (0, 0, 255)
    cv2.putText(rgb, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(rgb, "RGB", (20, rgb.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)

    target_h = 480
    scale = target_h / rgb.shape[0]
    rgb_r = cv2.resize(rgb, (int(rgb.shape[1] * scale), target_h))
    depth_r = render_depth_colormap(frame, height=target_h)
    cloud_r = render_pointcloud_view(clouds, result, size=target_h)

    gap = np.full((target_h, 8, 3), 40, dtype=np.uint8)
    return np.hstack([rgb_r, gap, depth_r, gap, cloud_r])


def show_matplotlib_3d(clouds: SceneClouds, result: MeasurementResult) -> None:
    """Интерактивное 3D-окно (вращение мышью)."""
    import matplotlib.pyplot as plt

    fig = plt.figure("RealSense 3D — object cloud", figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")

    table = clouds.table_points
    if table.shape[0] > 3000:
        table = table[:: table.shape[0] // 3000]
    if table.size:
        ax.scatter(table[:, 0], table[:, 1], table[:, 2], c="#666666", s=1, alpha=0.15)

    obj = clouds.object_points
    colors = clouds.object_colors_bgr[:, ::-1] / 255.0  # BGR -> RGB
    if obj.shape[0] > 8000:
        idx = np.linspace(0, obj.shape[0] - 1, 8000).astype(np.int32)
        obj = obj[idx]
        colors = colors[idx]
    ax.scatter(obj[:, 0], obj[:, 1], obj[:, 2], c=colors, s=2, alpha=0.9)

    corners = bbox_corners_mm(result)
    if corners is not None:
        edges = [
            (0, 1), (2, 3), (4, 5), (6, 7),
            (0, 2), (1, 3), (4, 6), (5, 7),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        for a, b in edges:
            pa, pb = corners[a], corners[b]
            ax.plot([pa[0], pb[0]], [pa[1], pb[1]], [pa[2], pb[2]], color="#22cc44", linewidth=1.5)

    ax.set_xlabel("X mm")
    ax.set_ylabel("Y mm")
    ax.set_zlabel("Z mm (depth)")
    title = "Object point cloud"
    if result.ok and result.dimensions:
        d = result.dimensions
        title = f"3D  |  {d.width_mm:.0f} x {d.length_mm:.0f} x {d.height_mm:.0f} mm"
    ax.set_title(title)
    ax.view_init(elev=65, azim=-70)
    plt.tight_layout()
    plt.show(block=False)
