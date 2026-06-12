# Задача 3: Multi-Agent System (MAS)

**Файл решения:** [`solved/task01/submission.ipynb`](../solved/task01/submission.ipynb)

## Условие

Построить иерархическую мультиагентную систему из 4 специализированных агентов, управляемых координатором. Агенты совместно обрабатывают запросы: поиск, анализ плюсов/минусов, ранжирование и добавление в корзину.

## Архитектура

```
Пользователь → CoordinatorAgent
                  ├── RetrieverAgent (LLM + инструменты: поиск, корзина)
                  │     — валидация категории по whitelist
                  │     — извлечение max_price через regex
                  ├── ProsAgent (LLM, только генерация)
                  │     — pre-initialization паттерн для парсинга
                  ├── ConsAgent (LLM, только генерация)
                  └── RankerAgent (логический, без LLM)
                        — фильтр по цене, сортировка по рейтингу ↓, цене ↑
```

- **CoordinatorAgent** — последовательный вызов через общий `AgentContext` (dataclass)
- **RetrieverAgent** — whitelist категорий (guard против галлюцинаций)
- **RankerAgent** — tie-break: при равном рейтинге — дешевле выше
- Условный вызов `add_to_cart` после ранжирования

## Технологии

- LangChain, dataclass-based shared context
- Yandex GPT, regex для извлечения цены

## Результаты

✅ 4/4 тестов:
- 3.A — полный цикл с корзиной
- 3.B — только поиск
- 3.C — tie-break ранжировщика
- 3.D — ранжировщик учитывает max_price

---
