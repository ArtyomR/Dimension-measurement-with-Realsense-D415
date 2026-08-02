from __future__ import annotations

from typing import Any

import numpy as np


def depth_to_points(
    depth_mm: np.ndarray,
    intrinsics: Any,
    depth_scale: float = 1.0,
    stride: int = 2,
) -> np.ndarray:
    """Преобразует карту глубины в облако точек (N, 3) в мм."""
    depth = depth_mm.astype(np.float32) * depth_scale
    h, w = depth.shape
    ys, xs = np.mgrid[0:h:stride, 0:w:stride]
    zs = depth[0:h:stride, 0:w:stride].reshape(-1)
    valid = (zs > 0) & np.isfinite(zs)
    xs = xs.reshape(-1)[valid].astype(np.float32)
    ys = ys.reshape(-1)[valid].astype(np.float32)
    zs = zs[valid]

    fx, fy = intrinsics.fx, intrinsics.fy
    ppx, ppy = intrinsics.ppx, intrinsics.ppy
    x = (xs - ppx) * zs / fx
    y = (ys - ppy) * zs / fy
    return np.column_stack((x, y, zs))


def fit_plane_ransac(points: np.ndarray, threshold_mm: float, iterations: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """RANSAC-плоскость стола. Возвращает (normal, point_on_plane)."""
    if points.shape[0] < 3:
        raise ValueError("Недостаточно точек для оценки плоскости")

    # Для top-down камеры стол — доминирующая глубина; отсекаем стены/пол дальше стола.
    z = points[:, 2]
    z_med = float(np.median(z))
    near_table = points[np.abs(z - z_med) <= 120.0]
    if near_table.shape[0] >= max(100, points.shape[0] // 10):
        points_for_plane = near_table
    else:
        points_for_plane = points

    best_inliers = np.zeros(points_for_plane.shape[0], dtype=bool)
    rng = np.random.default_rng(42)

    for _ in range(iterations):
        idx = rng.choice(points_for_plane.shape[0], size=3, replace=False)
        p0, p1, p2 = points_for_plane[idx]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(normal)
        if norm < 1e-6:
            continue
        normal = normal / norm
        distances = np.abs((points_for_plane - p0) @ normal)
        inliers = distances < threshold_mm
        if inliers.sum() > best_inliers.sum():
            best_inliers = inliers

    if best_inliers.sum() < 3:
        raise ValueError("Не удалось найти плоскость стола")

    inlier_points = points_for_plane[best_inliers]
    centroid = inlier_points.mean(axis=0)
    _, _, vh = np.linalg.svd(inlier_points - centroid, full_matrices=False)
    normal = vh[-1]
    # Нормаль направлена к камере (против оси Z глубины).
    if normal[2] > 0:
        normal = -normal
    return normal, centroid


def estimate_height_mm(
    object_points: np.ndarray,
    plane_normal: np.ndarray,
    plane_point: np.ndarray,
    table_z_mm: float,
) -> float:
    """Высота предмета: максимум из расстояния до плоскости и разницы глубин."""
    signed = (object_points - plane_point) @ plane_normal
    plane_height = float(np.percentile(signed, 95))
    # Для камеры сверху объект ближе → меньший Z.
    object_top_z = float(np.percentile(object_points[:, 2], 5))
    depth_height = max(table_z_mm - object_top_z, 0.0)
    # Берём согласованную оценку; отсекаем явно нереальные значения.
    height = min(max(plane_height, 0.0), max(depth_height, 0.0) + 15.0)
    height = max(height, min(plane_height, depth_height))
    # Более устойчиво: медиана двух оценок, если они близки.
    if abs(plane_height - depth_height) < 25.0:
        return float((plane_height + depth_height) / 2.0)
    return float(depth_height if depth_height > 0 else plane_height)


def bbox_on_table(
    points: np.ndarray,
    plane_normal: np.ndarray,
    plane_point: np.ndarray,
    signed_heights: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Оценивает ширину, длину и высоту объекта относительно плоскости стола."""
    z_axis = plane_normal / np.linalg.norm(plane_normal)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(np.dot(ref, z_axis)) > 0.95:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_axis = np.cross(ref, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)

    local = (points - plane_point) @ np.column_stack((x_axis, y_axis, z_axis))
    # Перцентили отсекают выбросы depth-шума по краям объекта.
    low = np.percentile(local[:, :2], 2, axis=0)
    high = np.percentile(local[:, :2], 98, axis=0)
    width = float(high[0] - low[0])
    length = float(high[1] - low[1])
    if signed_heights is not None and signed_heights.size:
        height = float(np.percentile(signed_heights, 95))
    else:
        height = float(max(np.percentile(local[:, 2], 95) - np.percentile(local[:, 2], 5), 0.0))
    return width, length, height


def largest_height_cluster(points: np.ndarray, cell_mm: float = 15.0) -> np.ndarray:
    """Оставляет крупнейший кластер точек по проекции на столстости (XY камеры)."""
    if points.shape[0] == 0:
        return points
    xy = points[:, :2]
    mins = xy.min(axis=0)
    grid = np.floor((xy - mins) / cell_mm).astype(np.int32)
    # Кодируем ячейки в ключи
    keys = grid[:, 0] * 100_000 + grid[:, 1]
    unique, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    if unique.size == 1:
        return points

    # Связность 4-соседей на занятых ячейках
    occupied = {tuple(g) for g in grid}
    visited: set[tuple[int, int]] = set()
    best_cells: set[tuple[int, int]] = set()

    for cell in occupied:
        if cell in visited:
            continue
        stack = [cell]
        component: set[tuple[int, int]] = set()
        while stack:
            cur = stack.pop()
            if cur in visited or cur not in occupied:
                continue
            visited.add(cur)
            component.add(cur)
            x, y = cur
            stack.extend(((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)))
        if len(component) > len(best_cells):
            best_cells = component

    keep = np.array([tuple(g) in best_cells for g in grid], dtype=bool)
    return points[keep]
