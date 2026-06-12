# Задача B: Novel View Synthesis

**Файлы решения:** [`workdir/`](workdir/)

## Условие

По 12 изображениям (6 камер × 2 временных метки t0/t1, разница 1-2 сек), плотному LiDAR-облаку точек и camera poses предсказать изображение с указанной камеры в средний момент времени между t0 и t1. Датасет автономного вождения.

**Данные:**  
- 6 камер: front, rear, left_fwd, left_bwd, right_fwd, right_bwd  
- LiDAR: ~300K-1.5M точек на сэмпл  
- Camera intrinsics, 4×4 camera-to-world poses  
- OpenCV coordinate system (x right, y down, z forward)

**Оценка:** PSNR (нормализован 0-100). PSNR ≤ 10 dB = 0, ≥ 30 dB = 100.  
**Лидерборд:** 300 public + 700 private сэмплов  
**Ограничения:** 10 сабмитов/24ч, макс 40 всего

## Подход

- Использование RIFE (Real-Time Intermediate Flow Estimation) для интерполяции кадров
- Итеративные улучшения flow-based архитектуры:
  - `baseline_flow.py` — базовая реализация на основе RIFE
  - `improved_flow.py` — первая итерация улучшений
  - `improved_flow_v2.py` — финальная версия с оптимизациями
- Визуализация через `visualize_sample.py` (plotly для 3D-инспекции)

## Технологии

- RIFE (ECCV2022) — deep frame interpolation
- LiDAR point cloud projection
- OpenCV, plotly (визуализация)
- Camera geometry, coordinate transforms

## Результаты

- Множественные итерации сабмитов (40+ submission-директорий)
- Итеративное улучшение flow-based подхода

---
