# Задача B: Русско-абхазский перевод (Low-Resource)

**Файлы решений:**  
- [`submissions/nllb/solution.py`](submissions/nllb/solution.py) — NLLB-200  
- [`submissions/gemma-fewshot/solution.py`](submissions/gemma-fewshot/solution.py) — Gemma-4 few-shot  
- [`submissions/baseline/solution.py`](submissions/baseline/solution.py) — Gemma-4 baseline

## Условие

Перевести 515 примеров с русского на абхазский — низкоресурсный язык с уникальными кириллическими буквами (ӷ, ӡ, қ, ҟ, ԥ, ҭ, ҳ, ҵ, ҷ, ҽ, ҿ, ҩ, џ, ь, ә, ҕ, ҧ). Gemma-4 не знает абхазского. Лимит 30 мин, L4 GPU.

**Данные:** параллельный корпус ab-ru-parallel.csv (~185K пар) + абхазский монолингвальный корпус (~280 строк)  
**Baseline:** копировать русский текст → 5.2 BLEU  
**Лучший известный результат:** 17.6 BLEU

## Решения

### NLLB-200 (предпочтительное)
- `facebook/nllb-200-distilled-600M` (~1.5 GB) — native support абхазского (`abk_Abkh`)
- Seq2Seq с `forced_bos_token_id` = Abkhaz language token
- Лёгкая модель, быстрый инференс

### Gemma-4 few-shot
- 5 случайных примеров (seed=42) из параллельного корпуса в промпте
- Инструкция: выводить ТОЛЬКО текст перевода
- Недостаток: Gemma-4 не знает абхазского, хуже качество

### Gemma-4 baseline (без few-shot)
- Простой промпт без примеров — наихудшее качество

## Технологии

- HuggingFace Transformers, AutoProcessor, AutoModelForCausalLM
- facebook/nllb-200-distilled-600M
- google/gemma-4-E2B-it (few-shot)
- sacrebleu для BLEU

## Результаты

- Успешный инференс всех 515 примеров
- NLLB — оптимальный баланс скорости/качества для low-resource языка
- Few-shot Gemma-4 даёт улучшение vs baseline, но уступает NLLB

---
