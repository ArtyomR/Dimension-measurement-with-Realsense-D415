from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

try:
    import pyrealsense2 as rs
except ImportError:  # pragma: no cover
    rs = None

from .config import AppConfig, CameraConfig


@dataclass
class FrameBundle:
    color: np.ndarray
    depth_mm: np.ndarray
    depth_scale: float
    intrinsics: object


class RealSenseD415:
    """Обёртка над Intel RealSense D415."""

    def __init__(self, config: Optional[CameraConfig] = None) -> None:
        if rs is None:
            raise RuntimeError(
                "pyrealsense2 не установлен. Установите Intel RealSense SDK и пакет pyrealsense2."
            )
        self.config = config or AppConfig.load().camera
        self.pipeline = rs.pipeline()
        self.align = rs.align(rs.stream.color)
        self._profile = None
        self._depth_scale = 1.0

    def start(self) -> None:
        cfg = rs.config()
        cfg.enable_stream(
            rs.stream.color,
            self.config.color_width,
            self.config.color_height,
            rs.format.bgr8,
            self.config.fps,
        )
        cfg.enable_stream(
            rs.stream.depth,
            self.config.depth_width,
            self.config.depth_height,
            rs.format.z16,
            self.config.fps,
        )
        self._profile = self.pipeline.start(cfg)
        depth_sensor = self._profile.get_device().first_depth_sensor()
        self._depth_scale = depth_sensor.get_depth_scale()

        for _ in range(self.config.warmup_frames):
            self.pipeline.wait_for_frames(10000)

    def stop(self) -> None:
        self.pipeline.stop()

    def capture(self) -> FrameBundle:
        frames = self.pipeline.wait_for_frames(10000)
        aligned = self.align.process(frames)
        depth_frame = aligned.get_depth_frame()
        color_frame = aligned.get_color_frame()
        if not depth_frame or not color_frame:
            raise RuntimeError("Не удалось получить кадр с камеры")

        depth_raw = np.asanyarray(depth_frame.get_data())
        color = np.asanyarray(color_frame.get_data())
        intrinsics = depth_frame.profile.as_video_stream_profile().intrinsics
        # RealSense depth_scale даёт метры; переводим карту глубины в миллиметры.
        depth_mm = depth_raw.astype(np.float32) * (self._depth_scale * 1000.0)
        return FrameBundle(
            color=color,
            depth_mm=depth_mm,
            depth_scale=1.0,
            intrinsics=intrinsics,
        )

    def __enter__(self) -> "RealSenseD415":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


class MockRealSense:
    """Синтетический источник кадров для отладки без камеры."""

    def __init__(self, box_size_mm: tuple[float, float, float] = (120.0, 80.0, 45.0)) -> None:
        self.box_size_mm = box_size_mm
        self.config = AppConfig.load().camera

    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None

    def capture(self) -> FrameBundle:
        w, h = self.config.depth_width, self.config.depth_height
        table_depth = 800.0
        depth = np.full((h, w), table_depth, dtype=np.float32)
        color = np.zeros((h, w, 3), dtype=np.uint8)
        color[:] = (40, 40, 40)

        class Intrinsics:
            fx = fy = 600.0
            ppx = w / 2
            ppy = h / 2

        intrinsics = Intrinsics()
        width_mm, length_mm, height_mm = self.box_size_mm
        bw = max(10, int(width_mm / table_depth * intrinsics.fx))
        bl = max(10, int(length_mm / table_depth * intrinsics.fy))
        cx, cy = w // 2, h // 2
        x0, x1 = cx - bw // 2, cx + bw // 2
        y0, y1 = cy - bl // 2, cy + bl // 2
        top = table_depth - height_mm

        depth[y0:y1, x0:x1] = top
        color[y0:y1, x0:x1] = (180, 120, 60)

        return FrameBundle(color=color, depth_mm=depth, depth_scale=1.0, intrinsics=intrinsics)

    def __enter__(self) -> "MockRealSense":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
