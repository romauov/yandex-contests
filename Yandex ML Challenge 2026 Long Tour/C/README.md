# Задача C: Effective Inference on School Questions

**Файлы решения:** [`solution.py`](solution.py), [`train_lora.py`](train_lora.py)

## Условие

Обучить / настроить маленькую модель Qwen3-0.6B отвечать на школьные вопросы (русский язык: "разобрать слово по составу", математика: "сколько будет 3/4 + 7/8", химия, английская грамматика) на уровне большой LLM. Строгие ограничения по времени и ресурсам.

**Модель:** Qwen3-0.6B (~1.2 GB)  
**Инференс:** vLLM 0.11.0  
**Оценка:** LLM-as-judge  
**Ограничения:** L4 GPU, 15 GB VRAM, 8 CPU, 15 мин на 4000 запросов, без интернета  
**Данные:** 10K строк школьных вопросов + ответов (Parquet), опционально для fine-tuning

## Решение

- **vLLM batch inference** с `SamplingParams(temperature=0.0)` для детерминированных ответов
- `enable_thinking=False` — подавление chain-of-thought токенов
- Chat template Qwen3 для форматирования запросов
- **LoRA fine-tuning** — `train_lora.py` для дообучения на 10K датасете

## Технологии

- vLLM 0.11.0, Qwen3-0.6B
- LoRA (Low-Rank Adaptation)
- HuggingFace Transformers + PEFT

## Результаты

- Базовая линия: Qwen3-0.6B + vLLM без fine-tuning
- Эксперименты с LoRA для улучшения качества
- 15 мин лимит на 4000 запросов

---
