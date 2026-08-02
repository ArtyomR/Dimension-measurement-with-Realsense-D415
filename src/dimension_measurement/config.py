from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class CameraConfig:
    model: str = "D415"
    color_width: int = 640
    color_height: int = 480
    depth_width: int = 640
    depth_height: int = 480
    fps: int = 30
    warmup_frames: int = 30


@dataclass
class MeasurementConfig:
    min_object_height_mm: float = 8.0
    max_object_height_mm: float = 400.0
    max_object_distance_mm: float = 1500.0
    plane_distance_threshold_mm: float = 6.0
    min_object_points: int = 80
    temporal_median_frames: int = 3


@dataclass
class SortingLimits:
    pak_max: tuple[float, float, float] = (500.0, 500.0, 500.0)
    sorter_min: tuple[float, float, float] = (10.0, 10.0, 10.0)
    sorter_max: tuple[float, float, float] = (450.0, 320.0, 320.0)


@dataclass
class AppConfig:
    camera: CameraConfig
    measurement: MeasurementConfig
    sorting_limits: SortingLimits

    @classmethod
    def load(cls, path: Optional[str | Path] = None) -> "AppConfig":
        config_path = Path(path) if path else Path(__file__).resolve().parents[2] / "config.yaml"
        with config_path.open("r", encoding="utf-8") as handle:
            raw: dict[str, Any] = yaml.safe_load(handle)

        limits = raw.get("sorting_limits", {})
        return cls(
            camera=CameraConfig(**raw.get("camera", {})),
            measurement=MeasurementConfig(**raw.get("measurement", {})),
            sorting_limits=SortingLimits(
                pak_max=tuple(limits.get("pak_max", [500, 500, 500])),
                sorter_min=tuple(limits.get("sorter_min", [10, 10, 10])),
                sorter_max=tuple(limits.get("sorter_max", [450, 320, 320])),
            ),
        )
