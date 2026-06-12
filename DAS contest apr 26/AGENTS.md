# AGENTS.md

## Правило работы с этим репозиторием

**Перед написанием любого кода для AI Agent систем ОБЯЗАТЕЛЬНО:**

1. Прочитать `guide/README.md` — общее оглавление
2. Изучить соответствующий раздел руководства в `guide/`
3. Использовать подключение (Yandex GPT) для работы с моделью

## Workflow

```
tasks/task_number.ipynb → AI Agent → solved/task_number/submission.ipynb
```

1. Задачи берутся из папки `tasks/` в формате `task_number.ipynb`
2. AGENT анализирует задачу, изучает guide
3. Решение подготавливается в формате `submission.ipynb`
4. Выполненные задачи сохраняются в папку `solved/task_number/`
5. Используется подключение (Yandex GPT) с правильной конфигурацией

## Подключение

### Тестовая среда
```python
MODEL_NAME = "gpt-oss-20b"
os.environ["OPENAI_API_KEY"] = os.environ.get("OPENAI_API_KEY", "{{YANDEX_API_KEY}}")
llm = ChatOpenAI(model=MODEL_NAME, temperature=0)
```

### Локальное тестирование
```python
import os
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

FOLDER_ID = "{{YANDEX_FOLDER_ID}}"
MODEL_NAME = "gpt-oss-20b"
BASE_URL = "https://ai.api.cloud.yandex.net/v1"
YA_KEY = "{{YANDEX_API_KEY}}"

llm = ChatOpenAI(
    model=MODEL_NAME,
    temperature=0,
    api_key=YA_KEY,
    base_url=BASE_URL,
    extra_body={"folder_id": FOLDER_ID}
)

# Простой вызов
response = llm.invoke([HumanMessage(content="Привет")])
print(response.content)
```

## Доступные разделы руководства

| Раздел | Описание |
|--------|----------|
| [Введение в AI Agents](guide/01-intro-agents.md) | Agent Loop, базовая архитектура |
| [Инструменты](guide/02-tools.md) | Создание tool, MCP |
| [Память и Guardrails](guide/03-memory-guardrails.md) | Memory, RAG, безопасность |
| [Многоагентные системы](guide/04-multi-agent-systems.md) | MAS, Coordinator, Critic |
| [Оценка агентов](guide/05-evaluation.md) | Task basket, Graders |
| [Production](guide/06-production.md) | Observability, безопасность |

## Репозиторий

Образовательные материалы по AI Agents Week 2026. Задачи → Jupyter ноутбуки с решениями.