# Задача A: Adaptive Puzzle Solving

**Файлы решения:** [`baseline/`](baseline/)

## Условие

Разработать универсальный алгоритм для решения обратимых дискретных головоломок. Среда — единый API `gym.py` (состояние + обратимые действия + целевое состояние). Скрытые головоломки имеют тот же API, но неизвестны участникам. Только CPU (8 ядер).

**Открытые типы головоломок:**
- **15-puzzle** (`game_15_2d`) — классические пятнашки 4×4
- **Lights Out** (`toggle_lights`) — тоггл бинарной матрицы 7×7
- **Varikon cylinder** (`cylinder_game`) — вращающийся цилиндр 6×6

## Решение

- **ValueNet:** per-token MLP embeddings + mean+max pooling + MLP head + softplus
- **Состояние → вектор:** 15-dim на ячейку (3D позиция, тип/значение, целевой тип/значение, флаги совпадения)
- **Поиск:** Weighted A\* с обученной эвристикой V(s): f = g + w*V
- **Генерация данных:** backward walks из решённого состояния с `max_walk=200` → 100K пар состояние/расстояние
- **Обучение:** ValueNet (MLP), cosine annealing LR (1e-3 → 1e-5, 100 эпох)
- **Дедупликация:** MD5-based (в 10-50x быстрее JSON)
- **Fallback:** greedy BFS при нехватке памяти

### Улучшения против оригинального baseline
- Weighted A\* (w=2.0) вместо обычного A\*
- Увеличенная модель (256 hidden, ~290K params)
- Удвоенный max_nodes (200K)
- Greedy fallback solver для высоковетвистых головоломок

## Технологии

- PyTorch (CPU-only), numpy
- A\* + Weighted A\*
- MD5-based dedup
- Cosine annealing LR scheduler

## Результаты

- Score = baseline_length / moves (capped at 2.0)
- 50/50 time split между A\* и greedy fallback
- Универсальный решатель без подстройки под конкретный тип

---
