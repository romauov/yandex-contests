# Руководство по созданию AI Agent систем

Практическое руководство по разработке production-ready AI Agent систем на основе материалов курса Agents Week 2026.

## Содержание

### Теоретические основы

1. **[Введение в AI Agents](01-intro-agents.md)**
   - Архитектура Agent Loop (Thought → Action → Observation)
   - Компоненты Agent системы
   - Базовый ReAct Agent на LangGraph
   - 📊 Источник: `source_data/Семинар 3` (строки 384–520)

2. **[Инструменты и Tool Calling](02-tools.md)**
   - Создание инструментов с `@tool` декоратором
   - MCP протокол
   - Обработка tool вызовов
   - 📊 Источник: `source_data/Лекция 1.2 Tools. MCP.ipynb`

3. **[Память и Guardrails](03-memory-guardrails.md)**
   - Краткосрочная память (MemorySaver)
   - Долгосрочная память (профили пользователей)
   - RAG и HyDE для политик авиакомпании
   - PII masking, input/output guards
   - Human-in-the-Loop с interrupt
   - 📊 Источник: `source_data/Семинар 2 Memory and Guardrails.ipynb`

### Архитектуры

4. **[Многоагентные системы](04-multi-agent-systems.md)**
   - Hierarchical MAS архитектура
   - Coordinator Agent
   - Специализированные агенты (flight, policy, booking)
   - Critic Agent для верификации
   - Benchmark трех архитектур
   - 📊 Источник: `source_data/Семинар 3 AI Agent Workflow` (строки 730–2292)

### Тестирование и оценка

5. **[Оценка агентов](05-evaluation.md)**
   - Task basket — создание и балансировка
   - State Grader и Policy Grader
   - Iron User для диалогов
   - LLM-as-Judge
   - 📊 Источник: `source_data/Семинар 4 Agent Evaluation.ipynb`

### Production

6. **[Production Engineering](06-production.md)**
   - Логирование и мониторинг (Langfuse, OpenTelemetry)
   - Retry логика (exponential backoff, circuit breaker)
   - Безопасность (rate limiting)
   - Best practices для production
   - 📊 Источник: `source_data/Лекция 5.1 + 5.2 Production Engineering`

## Быстрый старт

### Минимальный ReAct Agent

```python
# Полный код: source_data/Семинар 3 AI Agent Workflow (строки 440-520)

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

# 1. Определить инструменты
@tool
def search_flights(origin: str, destination: str, date: str) -> str:
    """Поиск рейсов между городами."""
    pass

# 2. Создать LLM с инструментами
llm = ChatOpenAI(model="gpt-4.1-nano", temperature=0)
llm_with_tools = llm.bind_tools([search_flights])

# 3. Определить узел агента
def agent_node(state):
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

# 4. Создать граф
graph = StateGraph(MessagesState)
graph.add_node("agent", agent_node)
graph.add_node("tools", ToolNode([search_flights]))
graph.set_entry_point("agent")
graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
graph.add_edge("tools", "agent")

# 5. Скомпили��овать
app = graph.compile()
```

## Алгоритм выбора архитектуры

```
Запрос → Сложность?
              │
    ┌─────────┴─────────┐
    ▼                   ▼
  Простой (1-2)       Сложный (3+)
    │                   │
    ▼                   ▼
 Single Agent      Критическая область?
                       │
              ┌────────┴────────┐
              ▼                 ▼
           Да (финансы)       Нет
              │                 │
              ▼                 ▼
         MAS + Critic     Hierarchical MAS
```

## Сравнение архитектур

| Архитектура | Время | Инструменты | Балл |
|-------------|-------|---------------|------|
| Single Agent | 4.6s | 1.7 | 6.0/10 |
| Hierarchical MAS | 15.4s | 3.0 | 9.3/10 |
| MAS + Critic | 21.2s | 3.0 | 10.0/10 |

## Рекомендации по использованию

- **Простые запросы (1-2 инструмента)** → Single Agent (быстро, дешево)
- **Сложные много доменные запросы (3+ инструментов)** → Hierarchical MAS (гарантированное покрытие)
- **Критические области (финансы, медицина)** → MAS + Critic (верификация качества)

## Материалы курса

| Тип | Название | Описание |
|-----|----------|----------|
| Лекция | 1.1 Intro to AI Agents LLM | Введение в AI Agents |
| Лекция | 1.2 Tools. MCP | Инструменты и MCP |
| Лекция | 2 Memory and Guardrails | Память и безопасность |
| Лекция | 3 Multi-Agent Systems | Многоагентные системы |
| Лекция | 4 Agent Evaluation | Оценка агентов |
| Лекция | 5.1-5.2 Production Engineering | Production |
| Семинар | 1.1 Intro | Практика: базовый агент |
| Семинар | 2 Memory and Guardrails | Практика: память, guardrails |
| Семинар | 3 Multi-Agent Systems | Практика: MAS |
| Семинар | 4 Evaluation | Практика: evaluation |

## Авторы и лицензия

Материалы курса Agents Week 2026