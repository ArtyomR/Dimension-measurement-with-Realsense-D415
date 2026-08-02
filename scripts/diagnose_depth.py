"""Диагностика глубины и сегментации объекта."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dimension_measurement.config import AppConfig
from dimension_measurement.geometry import depth_to_points, fit_plane_ransac
from dimension_measurement.realsense_camera import RealSenseD415


def main() -> None:
    cfg = AppConfig.load()
    with RealSenseD415(cfg.camera) as cam:
        frame = cam.capture()
        raw = frame.depth_mm.astype(np.float32)
        valid = raw[raw > 0]
        print("depth_scale", frame.depth_scale)
        print("raw min/med/max", float(valid.min()), float(np.median(valid)), float(valid.max()))
        mm = valid * frame.depth_scale * 1000.0
        print("mm min/med/max", float(mm.min()), float(np.median(mm)), float(mm.max()))

        pts = depth_to_points(
            frame.depth_mm,
            frame.intrinsics,
            depth_scale=frame.depth_scale * 1000.0,
            stride=2,
        )
        pts = pts[np.linalg.norm(pts, axis=1) <= 2000]
        print("points", pts.shape)
        normal, p0 = fit_plane_ransac(pts, threshold_mm=5.0)
        h = (pts - p0) @ normal
        print("normal", normal)
        print("height pct", np.percentile(h, [1, 5, 50, 95, 99]).round(1))
        for thr in (2, 5, 10, 15, 20):
            mask = (h > thr) & (h < 400)
            print(f"h>{thr}mm and <400:", int(mask.sum()), "max_h", float(h[mask].max()) if mask.any() else None)


if __name__ == "__main__":
    main()
