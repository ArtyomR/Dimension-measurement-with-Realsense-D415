# Прототип измерения габаритов (Intel RealSense D415)

Модуль Computer Vision для системы предварительной сортировки товаров (ПАК).  
По кадру depth-камеры определяет габариты предмета на столе: **ширину, длину и высоту** (мм), проверяет лимиты сортировки и показывает результат в RGB / Depth / 3D.

Код написан и отлажен с использованием Cursor.

---

## Возможности

| Функция | Описание |
|---------|----------|
| Захват с D415 | Синхронные RGB + depth, выравнивание по color |
| Измерение габаритов | Ширина × длина × высота над плоскостью стола |
| Preview | Страница **RGB \| Depth \| 3D cloud** + интерактивное 3D (matplotlib) |
| Mock-режим | Работа без камеры (синтетическая сцена) |
| JSON-вывод | Результат для интеграции с Decision Engine |
| Правила ПАК | Проверка `fits_pak` / `fits_sorter` по лимитам из постановки |
| Конфиг | `config.yaml` — разрешение, пороги, лимиты |

Сейчас реализован этап **измерения**. Детекция/классификация «округлости» и управление механизмами — следующие модули.

---

## Требования

- Windows 10/11
- Камера **Intel RealSense D415** (USB 3.x)
- [Intel RealSense SDK 2.0](https://github.com/realsenseai/librealsense/releases) (Viewer + runtime)
- Python **3.10–3.14** (проверено с 3.14 + `pyrealsense2 2.58.3`)

Перед запуском закройте **Intel RealSense Viewer** — иначе камера будет занята.

---

## Установка

```bash
cd Prototype
py -3 -m pip install -r requirements.txt
```

Зависимости: `numpy`, `opencv-python`, `pyrealsense2`, `PyYAML`, `matplotlib`.

SDK обычно ставится в `Documents\RealSense SDK 2.0` или `Program Files`. Для Python достаточно пакета `pyrealsense2`.

---

## Быстрый старт

```bash
# Одно измерение с камеры (текст в консоль)
python main.py

# Страница просмотра: RGB + карта глубины + 3D
python main.py --preview

# То же без интерактивного matplotlib-окна
python main.py --preview --no-interactive-3d

# JSON + сохранение страницы просмотра
python main.py --preview --json --save-image capture.jpg

# Без камеры (отладка алгоритма)
python main.py --mock --mock-size 120 80 45 --preview
```

### Аргументы CLI

| Аргумент | Назначение |
|----------|------------|
| `--preview` | Окно просмотра RGB \| Depth \| 3D |
| `--no-interactive-3d` | Только OpenCV-панель, без matplotlib 3D |
| `--json` | Вывод результата в JSON |
| `--save-image PATH` | Сохранить кадр / страницу preview |
| `--mock` | Синтетическая сцена без камеры |
| `--mock-size W L H` | Размер mock-предмета, мм |
| `--config PATH` | Путь к `config.yaml` |

---

## Алгоритм измерения

1. Захват aligned RGB + depth (глубина в **миллиметрах**).
2. Построение облака точек по intrinsics камеры.
3. Фильтрация по дистанции и полосе глубин вокруг стола.
4. RANSAC — оценка плоскости стола.
5. Сегментация точек предмета над столом + крупнейший кластер.
6. Bounding box в системе координат стола; высота — по плоскости и разнице depth.
7. Опционально: медиана по нескольким кадрам (`temporal_median_frames`).

### Оси (камера сверху над столом)

| Габарит | Смысл |
|---------|--------|
| Ширина (`width_mm`) | Ось X камеры |
| Длина (`length_mm`) | Ось Y камеры (вдоль конвейера) |
| Высота (`height_mm`) | Перпендикулярно плоскости стола |

Камеру закрепите жёстко над зоной накопителя.

---

## Использование как модуля

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path("src").resolve()))

from dimension_measurement import DimensionMeasurer

with DimensionMeasurer() as measurer:
    result = measurer.measure_once()
    if result.ok:
        d = result.dimensions
        print(d.width_mm, d.length_mm, d.height_mm)
        print("ПАК:", measurer.fits_pak(d))
        print("Сортировщик:", measurer.fits_sorter(d))

# Preview / облака точек
with DimensionMeasurer() as measurer:
    frame = measurer._camera.capture()
    result, clouds = measurer.analyze_frame(frame)
    # clouds.object_points, clouds.table_points, ...
```

Пример JSON:

```json
{
  "status": "ok",
  "dimensions_mm": { "width": 116.9, "length": 234.0, "height": 78.6 },
  "confidence": 1.0,
  "object_points": 9765,
  "fits_pak": true,
  "fits_sorter": true
}
```

Статусы: `ok`, `no_object`, `low_points`, `camera_error`.

---

## Конфигурация (`config.yaml`)

```yaml
camera:          # разрешение / FPS / прогрев
measurement:     # пороги сегментации и высоты
sorting_limits:  # лимиты ПАК и основного сортировщика
```

Ключевые параметры измерения:

| Параметр | По умолчанию | Смысл |
|----------|--------------|--------|
| `min_object_height_mm` | 8 | Мин. высота над столом (отсекает шум) |
| `max_object_height_mm` | 400 | Макс. высота объекта |
| `max_object_distance_mm` | 1500 | Дальняя граница сцены |
| `plane_distance_threshold_mm` | 6 | Допуск RANSAC (устойчивее на ткани) |
| `min_object_points` | 80 | Мин. точек объекта |
| `temporal_median_frames` | 3 | Усреднение по кадрам |

Лимиты из постановки задачи:

- **ПАК:** ≤ 500 × 500 × 500 мм  
- **Основной сортировщик:** 10…450 × 10…320 × 10…320 мм  

---

## Структура проекта

```
Prototype/
├── main.py                          # CLI
├── config.yaml                      # настройки
├── requirements.txt
├── README.md
├── Doc/                             # PRD и постановка задачи
├── scripts/
│   └── diagnose_depth.py            # диагностика глубины / плоскости
└── src/dimension_measurement/
    ├── __init__.py
    ├── measurer.py                  # DimensionMeasurer, analyze_frame
    ├── realsense_camera.py          # D415 + MockRealSense
    ├── geometry.py                  # RANSAC, bbox, высота, кластер
    ├── clouds.py                    # облака точек для 3D
    ├── preview.py                   # RGB | Depth | 3D
    ├── models.py                    # ObjectDimensions, MeasurementResult
    └── config.py                    # загрузка YAML
```

---

## Интеграция в ПАК

Цепочка из PRD:

```text
Камера → CV (детекция → измерение → округлость) → Decision Engine → Controller
```

Этот прототип закрывает **измерение габаритов** и выдаёт признаки для правил:

1. Нарушены габариты → зона негабарита  
2. Габариты ОК (+ дальше проверка округлости) → основной сортировщик / доупаковка  

---

## Типичные проблемы

| Симптом | Что сделать |
|---------|-------------|
| `Frame didn't arrive` | Закрыть RealSense Viewer и другие клиенты камеры |
| `no_object` | Проверить освещение, что предмет на столе в кадре; ослабить пороги в `config.yaml` |
| Нет `cv2` / `matplotlib` | `pip install -r requirements.txt` |
| Занята камера | Отключить USB и подключить снова; только один процесс с pipeline |

Диагностика глубины:

```bash
python scripts/diagnose_depth.py
```

## Пример preview

![Capture result](https://github.com/ArtyomR/Dimension-measurement-with-Realsense-D415/blob/main/capture_result_2.png)
