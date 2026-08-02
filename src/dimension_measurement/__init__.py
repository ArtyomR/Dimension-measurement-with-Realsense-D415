"""Модуль измерения габаритов предмета по данным Intel RealSense D415."""

from .measurer import DimensionMeasurer
from .models import MeasurementResult, ObjectDimensions

__all__ = ["DimensionMeasurer", "MeasurementResult", "ObjectDimensions"]
