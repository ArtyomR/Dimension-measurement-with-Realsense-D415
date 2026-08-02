#!/usr/bin/env python3
"""Прототип измерения габаритов предмета через Intel RealSense D415."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from dimension_measurement import DimensionMeasurer
from dimension_measurement.config import AppConfig
from dimension_measurement.preview import build_preview_image, show_matplotlib_3d


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Измерение габаритов предмета (ширина, длина, высота) по камере RealSense D415.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Режим без камеры: синтетическая сцена для проверки алгоритма",
    )
    parser.add_argument(
        "--mock-size",
        nargs=3,
        type=float,
        metavar=("WIDTH", "LENGTH", "HEIGHT"),
        default=[120.0, 80.0, 45.0],
        help="Размер синтетического предмета в мм (только с --mock)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config.yaml",
        help="Путь к config.yaml",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Показать страницу просмотра: RGB + depth + 3D",
    )
    parser.add_argument(
        "--no-interactive-3d",
        action="store_true",
        help="Не открывать интерактивное matplotlib 3D-окно (только панель в OpenCV)",
    )
    parser.add_argument(
        "--save-image",
        type=Path,
        help="Сохранить аннотированный кадр / страницу просмотра в файл",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Вывести результат в JSON",
    )
    return parser


def print_human(result) -> None:
    if not result.ok or result.dimensions is None:
        print(f"Ошибка измерения: {result.status.value} — {result.message}")
        return

    d = result.dimensions
    print("Габариты предмета:")
    print(f"  Ширина:  {d.width_mm:.1f} мм")
    print(f"  Длина:   {d.length_mm:.1f} мм")
    print(f"  Высота:  {d.height_mm:.1f} мм")
    print(f"Уверенность: {result.confidence:.2f}, точек объекта: {result.object_points}")


def run_preview(measurer: DimensionMeasurer, args) -> object:
    import cv2

    assert measurer._camera is not None
    frame = measurer._camera.capture()
    result, clouds = measurer.analyze_frame(frame)
    page = build_preview_image(frame, result, clouds)

    if clouds is not None and not args.no_interactive_3d:
        try:
            show_matplotlib_3d(clouds, result)
            print("Открыто интерактивное 3D-окно (вращение мышью).")
        except Exception as exc:  # noqa: BLE001 — preview должен жить без matplotlib
            print(f"Интерактивное 3D недоступно ({exc}). Показана 3D-панель в OpenCV.")

    cv2.imshow("RealSense D415 — RGB | Depth | 3D", page)
    print("Нажмите любую клавишу в окне OpenCV для выхода...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    try:
        import matplotlib.pyplot as plt

        plt.close("all")
    except Exception:
        pass

    if args.save_image:
        cv2.imwrite(str(args.save_image), page)
        print(f"Сохранено: {args.save_image}")
    return result


def main() -> int:
    args = build_parser().parse_args()
    config = AppConfig.load(args.config)

    measurer = DimensionMeasurer(
        config=config,
        use_mock=args.mock,
        mock_box_mm=tuple(args.mock_size),
    )

    result = None
    try:
        with measurer:
            if args.preview:
                result = run_preview(measurer, args)
            elif args.save_image:
                result = measurer.measure_and_annotate(args.save_image)
            else:
                result = measurer.measure_once()

            if args.json:
                payload = {
                    "status": result.status.value,
                    "message": result.message,
                    "confidence": result.confidence,
                    "object_points": result.object_points,
                }
                if result.dimensions:
                    payload["dimensions_mm"] = {
                        "width": result.dimensions.width_mm,
                        "length": result.dimensions.length_mm,
                        "height": result.dimensions.height_mm,
                    }
                    payload["fits_sorter"] = measurer.fits_sorter(result.dimensions)
                    payload["fits_pak"] = measurer.fits_pak(result.dimensions)
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                print_human(result)
                if result.ok and result.dimensions:
                    print()
                    print("Проверка по правилам сортировки:")
                    print(f"  Подходит для ПАК (<= 500 мм): {'да' if measurer.fits_pak(result.dimensions) else 'нет'}")
                    print(
                        "  Подходит для основного сортировщика "
                        f"(10..450 x 10..320 x 10..320 мм): "
                        f"{'да' if measurer.fits_sorter(result.dimensions) else 'нет'}"
                    )

    except RuntimeError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1

    if result is None:
        return 1
    return 0 if result.ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
