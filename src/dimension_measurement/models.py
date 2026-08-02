from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class MeasurementStatus(str, Enum):
    OK = "ok"
    NO_OBJECT = "no_object"
    LOW_POINTS = "low_points"
    CAMERA_ERROR = "camera_error"
    INVALID_CONFIG = "invalid_config"


@dataclass(frozen=True)
class ObjectDimensions:
    """Габариты предмета в миллиметрах.

    Оси заданы относительно плоскости стола под камерой:
    - width_mm  — ширина (ось X камеры),
    - length_mm — длина (ось Y камеры, направление конвейера),
    - height_mm — высота (ось Z, перпендикулярно столу).
    """

    width_mm: float
    length_mm: float
    height_mm: float

    def as_tuple(self) -> tuple[float, float, float]:
        return self.width_mm, self.length_mm, self.height_mm

    def sorted_edges(self) -> tuple[float, float, float]:
        """Три ребра от меньшего к большему (удобно для правил сортировки)."""
        return tuple(sorted(self.as_tuple()))


@dataclass
class MeasurementResult:
    status: MeasurementStatus
    dimensions: Optional[ObjectDimensions] = None
    confidence: float = 0.0
    object_points: int = 0
    message: str = ""
    debug: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == MeasurementStatus.OK and self.dimensions is not None
