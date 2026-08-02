from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np

from .clouds import SceneClouds, sample_colors_bgr
from .config import AppConfig
from .geometry import (
    bbox_on_table,
    depth_to_points,
    estimate_height_mm,
    fit_plane_ransac,
    largest_height_cluster,
)
from .models import MeasurementResult, MeasurementStatus, ObjectDimensions
from .realsense_camera import FrameBundle, MockRealSense, RealSenseD415


class DimensionMeasurer:
    """Измеряет габариты предмета на плоскости стола по depth-кадру RealSense."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        use_mock: bool = False,
        mock_box_mm: tuple[float, float, float] = (120.0, 80.0, 45.0),
    ) -> None:
        self.config = config or AppConfig.load()
        self.use_mock = use_mock
        self.mock_box_mm = mock_box_mm
        self._camera: Optional[Union[RealSenseD415, MockRealSense]] = None
        self.last_clouds: Optional[SceneClouds] = None

    def open(self) -> None:
        if self._camera is not None:
            return
        if self.use_mock:
            self._camera = MockRealSense(box_size_mm=self.mock_box_mm)
        else:
            self._camera = RealSenseD415(self.config.camera)
        self._camera.start()

    def close(self) -> None:
        if self._camera is not None:
            self._camera.stop()
            self._camera = None

    def __enter__(self) -> "DimensionMeasurer":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def measure_frame(self, frame: FrameBundle) -> MeasurementResult:
        result, _ = self.analyze_frame(frame)
        return result

    def analyze_frame(self, frame: FrameBundle) -> tuple[MeasurementResult, Optional[SceneClouds]]:
        cfg = self.config.measurement
        self.last_clouds = None
        points = depth_to_points(
            frame.depth_mm,
            frame.intrinsics,
            depth_scale=frame.depth_scale,
            stride=2,
        )
        if points.size == 0:
            return (
                MeasurementResult(
                    status=MeasurementStatus.NO_OBJECT,
                    message="Нет валидных точек глубины",
                ),
                None,
            )

        dist = np.linalg.norm(points, axis=1)
        points = points[dist <= cfg.max_object_distance_mm]
        if points.shape[0] < cfg.min_object_points:
            return (
                MeasurementResult(
                    status=MeasurementStatus.LOW_POINTS,
                    object_points=int(points.shape[0]),
                    message="Недостаточно точек сцены",
                ),
                None,
            )

        z_med = float(np.median(points[:, 2]))
        points = points[(points[:, 2] > z_med - cfg.max_object_height_mm - 50.0) & (points[:, 2] < z_med + 80.0)]
        if points.shape[0] < cfg.min_object_points:
            return (
                MeasurementResult(
                    status=MeasurementStatus.LOW_POINTS,
                    object_points=int(points.shape[0]),
                    message="Недостаточно точек около плоскости стола",
                ),
                None,
            )

        try:
            plane_normal, plane_point = fit_plane_ransac(
                points,
                threshold_mm=cfg.plane_distance_threshold_mm,
            )
        except ValueError as exc:
            return (
                MeasurementResult(
                    status=MeasurementStatus.NO_OBJECT,
                    message=str(exc),
                ),
                None,
            )

        signed_height = (points - plane_point) @ plane_normal
        above = signed_height > cfg.min_object_height_mm
        below = signed_height < -cfg.min_object_height_mm
        if below.sum() > above.sum():
            plane_normal = -plane_normal
            signed_height = -signed_height

        height_mask = (signed_height > cfg.min_object_height_mm) & (
            signed_height < cfg.max_object_height_mm
        )
        object_points = points[height_mask]
        table_points = points[~height_mask]
        if object_points.shape[0] < cfg.min_object_points:
            return (
                MeasurementResult(
                    status=MeasurementStatus.NO_OBJECT,
                    object_points=int(object_points.shape[0]),
                    message="Предмет не обнаружен на столе",
                ),
                None,
            )

        clustered = largest_height_cluster(object_points)
        if clustered.shape[0] >= cfg.min_object_points:
            object_points = clustered

        object_heights = (object_points - plane_point) @ plane_normal
        table_z = float(plane_point[2])
        width_mm, length_mm, _ = bbox_on_table(
            object_points,
            plane_normal,
            plane_point,
            signed_heights=object_heights,
        )
        height_mm = estimate_height_mm(object_points, plane_normal, plane_point, table_z_mm=table_z)
        height_mm = float(np.clip(height_mm, 0.0, cfg.max_object_height_mm))
        confidence = min(1.0, object_points.shape[0] / (cfg.min_object_points * 3))
        object_center = object_points.mean(axis=0)

        result = MeasurementResult(
            status=MeasurementStatus.OK,
            dimensions=ObjectDimensions(
                width_mm=round(width_mm, 1),
                length_mm=round(length_mm, 1),
                height_mm=round(height_mm, 1),
            ),
            confidence=round(confidence, 3),
            object_points=int(object_points.shape[0]),
            message="Измерение выполнено",
            debug={
                "plane_normal": plane_normal.tolist(),
                "plane_point": plane_point.tolist(),
                "table_z_mm": table_z,
                "object_center": object_center.tolist(),
            },
        )
        clouds = SceneClouds(
            scene_points=points,
            object_points=object_points,
            table_points=table_points,
            object_colors_bgr=sample_colors_bgr(object_points, frame),
            plane_normal=plane_normal,
            plane_point=plane_point,
        )
        self.last_clouds = clouds
        return result, clouds

    def measure_once(self) -> MeasurementResult:
        if self._camera is None:
            self.open()
        assert self._camera is not None

        frames = max(1, self.config.measurement.temporal_median_frames)
        results: list[MeasurementResult] = []
        for _ in range(frames):
            frame = self._camera.capture()
            results.append(self.measure_frame(frame))

        ok_results = [r for r in results if r.ok and r.dimensions]
        if not ok_results:
            return results[-1]

        widths = [r.dimensions.width_mm for r in ok_results if r.dimensions]
        lengths = [r.dimensions.length_mm for r in ok_results if r.dimensions]
        heights = [r.dimensions.height_mm for r in ok_results if r.dimensions]
        avg = ObjectDimensions(
            width_mm=round(float(np.median(widths)), 1),
            length_mm=round(float(np.median(lengths)), 1),
            height_mm=round(float(np.median(heights)), 1),
        )
        best = max(ok_results, key=lambda r: r.confidence)
        return MeasurementResult(
            status=MeasurementStatus.OK,
            dimensions=avg,
            confidence=best.confidence,
            object_points=best.object_points,
            message=f"Усреднено по {len(ok_results)} кадрам",
            debug=best.debug,
        )

    def measure_and_annotate(self, save_path: Optional[str | Path] = None) -> MeasurementResult:
        import cv2

        if self._camera is None:
            self.open()
        assert self._camera is not None

        frame = self._camera.capture()
        result = self.measure_frame(frame)
        overlay = frame.color.copy()

        text = "Объект не найден"
        color = (0, 0, 255)
        if result.ok and result.dimensions:
            d = result.dimensions
            text = f"W:{d.width_mm} L:{d.length_mm} H:{d.height_mm} mm"
            color = (0, 200, 0)

        cv2.putText(overlay, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        if save_path:
            cv2.imwrite(str(save_path), overlay)
        return result

    def fits_sorter(self, dimensions: ObjectDimensions) -> bool:
        limits = self.config.sorting_limits
        w, l, h = dimensions.as_tuple()
        min_w, min_l, min_h = limits.sorter_min
        max_w, max_l, max_h = limits.sorter_max
        return min_w <= w <= max_w and min_l <= l <= max_l and min_h <= h <= max_h

    def fits_pak(self, dimensions: ObjectDimensions) -> bool:
        max_w, max_l, max_h = self.config.sorting_limits.pak_max
        w, l, h = dimensions.as_tuple()
        return w <= max_w and l <= max_l and h <= max_h
