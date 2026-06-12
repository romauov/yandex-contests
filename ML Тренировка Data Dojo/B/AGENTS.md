# B. Русско-Абхазский переводчик

## Решение — Docker-контейнер

- **Вход:** `/workspace/input.pickle` — список `{"rid": int, "src": str}` (515 записей, ~78 символов, ≤3 предложений)
- **Выход:** `/workspace/output.json` — список `{"rid": int, "translation": str}` (без лишнего текста — он режет BLEU)
- **Entrypoint:** `ENTRYPOINT ["python3", "solution.py"]` в корне `/workspace`
- **Рабочий пример:** `ru-ab-gemma-4-baseline-submission/gemma-4/`

## Ограничения платформы

| Ресурс | Значение |
|---|---|
| GPU | 1× NVIDIA L4 (24 GB VRAM) |
| RAM | 16 GB |
| SSD | 93 GB IO |
| CPU | 4 vCPU (Ice Lake) |
| Образ | < 20 GB |
| Время | ≤ 30 мин на 515 примеров |
| Сеть | **нет** — всё в образе или архиве |
| Попыток | 4 / 24ч |

## Посылка решения

- **Плоский ZIP:** `Dockerfile`, `solution.py`, `weights/`, прочее — в корне архива, без обёрточной папки
- **Бейзлайн:** `ʙ = 5.2` (копирование), лучший известный `≈17.6`
- **Бейзлайн-модель** (`google/gemma-4-E2B-it`) **не знает абхазского** — нужен дообуч, другая модель или data mining

## Команды

```bash
# Подготовка весов (локально, один раз)
pip install -U "transformers==5.5.0" && python download_weights.py

# Сборка
docker build -t my-solution .

# Локальный прогон
mkdir -p out
docker run --rm --gpus all \
  -v "$PWD/example-input.pickle":/workspace/input.pickle \
  -v "$PWD/out":/workspace/out \
  my-solution
cat out/output.json
```

## Ключевые файлы

| Файл | Назначение |
|---|---|
| `ru-ab-gemma-4-baseline-submission/gemma-4/solution.py` | Точка входа, инференс через `transformers` |
| `ru-ab-gemma-4-baseline-submission/gemma-4/Dockerfile` | Базовый образ из Yandex Container Registry |
| `ab-ru-parallel.csv` | Параллельный корпус (ru,ab), ~185K пар |
| `ab-mono.txt` | Моноязычный абхазский корпус, ~280 строк |
| `task.md` | Полное описание задачи (русский) |

## Архитектурные заметки

- Нет CI, тестов, линтера, форматтера, тайпчекера, makefile, pyproject.toml — всё в одном скрипте
- Базовый образ: `cr.yandex/.../pytorch:2.8.0-cuda12.6-cudnn9-runtime` (PyTorch уже в слое, ускоряет сборку)
- `transformers==5.5.0` + `accelerate` — зависимость бейзлайна; можно менять
- Веса модели (~10 ГБ) скачиваются скриптом `download_weights.py` в `./weights/` и копируются в образ через `COPY . .`
- Batch size = 1 в бейзлайне; `device_map="auto"`, `dtype="auto"`
- Промпт бейзлайна: `"Ты профессиональный переводчик. Твоя задача перевести текст с русского на абхазский язык. ВАЖНО чтобы в ответе был только перевод без каких-либо комментариев и уточнений."` + исходный текст
- Используется `processor.apply_chat_template(..., enable_thinking=False)` + `processor.parse_response(response)`

## Данные

- Параллельный корпус (`ab-ru-parallel.csv`): столбцы `ru,ab`, заголовок есть, разделитель запятая, значения в кавычках если содержат запятую
- Моноязычный корпус (`ab-mono.txt`): одна строка = один пример, некоторые строки в кавычках, некоторые без
- Алфавит абхазского включает буквы: `ӷ ӡ қ ҟ ԥ ҭ ҳ ҵ ҷ ҽ ҿ ҩ џ ь ә ҕ ҧ`

## Готовые посылки (`submissions/`)

| Директория | Модель | Подход | Размер |
|---|---|---|---|
| `baseline/` | `google/gemma-4-E2B-it` | Простой промпт | ~9.6 ГБ |
| `gemma-fewshot/` | `google/gemma-4-E2B-it` | 5-shot из параллельного корпуса | ~9.6 ГБ + 59 МБ |
| `nllb/` | `facebook/nllb-200-distilled-600M` | Seq2Seq, знает абхазский (`abk_Abkh`) | ~1.5 ГБ (нужно скачать) |

### Для отправки:
```bash
# baseline (веса уже скопированы)
cd submissions/baseline && zip -r ../../baseline.zip . -x "*/__MACOSX/*"

# gemma-fewshot (веса уже скопированы)
cd submissions/gemma-fewshot && zip -r ../../gemma-fewshot.zip . -x "*/__MACOSX/*"

# nllb (сначала скачать веса)
cd submissions/nllb && python download_weights.py && zip -r ../../nllb.zip . -x "*/__MACOSX/*"
```
