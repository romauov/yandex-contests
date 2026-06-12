# 4. Многоагентные системы (MAS)

## Введение

Многоагентные системы используют несколько специализированных агентов, работающих together для решения сложных задач.

## Архитектуры MAS

```
┌─────────────────────────────────────────────────────────────────┐
│              МНОГОАГЕНТНЫЕ АРХИТЕКТУРЫ                    │
└─────────────────────────────────────────────────────────────────┘

       │                      │                      │
       ▼                      ▼                      ▼
┌─────────────┐      ┌─────────────┐      ┌─────────────┐
│  HIERARCHICAL│      │   COORDINATOR│     │   CRITIC       │
│  (иерархия)  │      │ (координатор)│    │   (критик)    │
│             │      │              │      │              │
│  Supervisor │      │   Planner   │      │   Reviewer    │
│     →       │      │     →       │      │     →         │
│  Subagents  │      │  Workers    │      │   Generator   │
└─────────────┘      └─────────────┘      └─────────────┘
       │                      │                      │
       ▼                      ▼                      ▼
  Delegation          Workflow              Iterative Refinement
```

---

## Сниппет 1: Supervisor Architecture

```python
# Источник: source_data/Семинар 3 AI Agent Workflow Multi-Agent Systems Multimodality.ipynb (строки 384-520)

from langgraph.graph import StateGraph
from typing import TypedDict
from langchain_core.messages import BaseMessage

class MASState(TypedDict):
    """Состояние многоагентной системы."""
    messages: list[BaseMessage]
    task: str              # Текущая задача
    agent_outputs: dict    # Выводы агентов
    final_response: str    # Финальный ответ


def create_supervisor_agent(sub_agents: list) -> StateGraph:
    """Создание супервизора с подчиненными агентами.
    
    Супервизор анализирует задачу и делегирует подходящему агенту.
    """
    graph = StateGraph(MASState)
    
    # Узел маршрутизации (супервизор)
    def supervisor_node(state: MASState) -> MASState:
        task = state["task"]
        
        # Простая маршрутизация по ключевым словам
        if any(kw in task.lower() for kw in ["поиск", "рейс", "расписание"]):
            return {"next_agent": "flight_searcher"}
        elif any(kw in task.lower() for kw in ["бронир", "билет", "купить"]):
            return {"next_agent": "booking_agent"}
        elif any(kw in task.lower() for kw in ["отмен", "изменить"]):
            return {"next_agent": "booking_manager"}
        else:
            return {"next_agent": "fallback"}
    
    # Узлы агентов
    for agent_name in sub_agents:
        graph.add_node(agent_name, create_agent_node(agent_name))
    
    # Условный переход от супервизора
    graph.add_conditional_edges(
        "supervisor",
        lambda state: state["next_agent"],
        sub_agents
    )
    
    # Объединение результатов
    def join_outputs(state: MASState) -> MASState:
        outputs = state.get("agent_outputs", {})
        # Объединяем все ответы агентов
        combined = "\n\n".join(outputs.values())
        return {"final_response": combined}
    
    graph.add_node("join", join_outputs)
    
    # Ребра
    for agent in sub_agents:
        graph.add_edge(agent, "join")
    
    graph.add_edge("__start__", "supervisor")
    graph.add_edge("join", "__end__")
    
    return graph.compile()
```

### Сниппет 2: Агент для поиска рейсов

```python
# Источник: source_data/Семинар 3 AI Agent Workflow Multi-Agent Systems Multimodality.ipynb (строки 384-520)

class FlightSearchAgent:
    """Агент для поиска рейсов (один из sub-agents)."""
    
    def __init__(self, tools: list):
        self.tools = tools
        self.prompt = """Ты агент для поиска авиарейсов.
        
Доступные инструменты:
- search_flights: поиск рейсов по маршруту и дате
- get_flight_details: получить детали конкретного рейса
- get_airports: получить список аэропортов

Инструкции:
1. Извлеки из запроса: город отправления, город прибытия, дата
2. Вызови search_flights для поиска рейсов
3. Если нужно больше деталей - вызови get_flight_details
4. Верни структурированный ответ с рейсами

Пример ответа:
Найдено 3 рейса из Moscow в Paris на 2026-04-15:

1. SU2454 (SVO→CDG)
   - Вылет: 08:00, Прилет: 11:30
   - Цена: 15,000 руб
   - Класс:economy

2. SU2456 (SVO→CDG)
   - Вылет: 14:00, Прилет: 17:30
   - Цена: 18,000 руб
   - Класс: business
"""
    
    def invoke(self, query: str, context: dict = None) -> str:
        # Использование LLM с инструментами
        messages = [{"role": "user", "content": self.prompt + "\n\nЗапрос: " + query}]
        
        # Tool calling loop (упрощенно)
        result = self.llm_with_tools.invoke(messages, tools=self.tools)
        
        # Обработка вызовов инструментов
        # ...
        
        return result


flight_searcher = FlightSearchAgent(tools=[search_flights, get_flight_details])
```

---

## Coordinator паттерн

### Сниппет 3: Planner → Workers

```python
# Источник: source_data/Семинар 3 AI Agent Workflow Multi-Agent Systems Multimodality.ipynb (строки 384-520)

def create_coordinator_workflow() -> StateGraph:
    """Coordinator: Планировщик разбивает задачу на подзадачи."""
    
    graph = StateGraph(MASState)
    
    # 1. Planner - разбивает задачу на подзадачи
    def planner_node(state: MASState) -> MASState:
        task = state["task"]
        
        # LLM генерирует план
        plan = llm.invoke(f"""Разбей задачу на подзадачи:
        
Задача: {task}

Верни план в форматеJSON:
[
  {{"task": "описание", "agent": "имя_агента", "priority": 1}},
  ...
]""")
        
        tasks = json.loads(plan)
        return {"sub_tasks": tasks}
    
    # 2. Fan-out ко всем агентам
    def executor_node(state: MASState) -> dict:
        # Выполняем подзадачи параллельно
        tasks = state.get("sub_tasks", [])
        
        results = {}
        for task in tasks:
            agent_name = task["agent"]
            # Вызов агента
            result = call_agent(agent_name, task["task"])
            results[agent_name] = result
        
        return {"agent_outputs": results}
    
    # 3. Fan-in - объединяем результаты
    def join_node(state: MASState) -> MASState:
        outputs = state["agent_outputs"]
        
        combined = "Результаты:\n\n"
        for agent, result in outputs.items():
            combined += f"\n--- {agent} ---\n{result}\n"
        
        return {"final_response": combined}
    
    # Добавляем узлы
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("join", join_node)
    
    # Ребра
    graph.add_edge("__start__", "planner")
    graph.add_edge("planner", "executor")
    graph.add_edge("executor", "join")
    graph.add_edge("join", "__end__")
    
    return graph.compile()


# Пример использования
# Задача: "Забронировать перелет на 15 апреля для 2 человек,
#          сравнить цены всех авиакомпаний"
# 
# План:
# 1. search_flights agent - ищет рейсы всех авиакомпаний
# 2. price_comparator agent - сравнивает цены
# 3. booking_agent - выполняет бронирование
#
# Выполнение параллельно → Объединение результатов
```

### Сниппет 4: Orchestrator с состоянием

```python
# Источник: source_data/Семинар 3 AI Agent Workflow Multi-Agent Systems Multimodality.ipynb (строки 384-520)

class OrchestratorState(TypedDict):
    """Состояние оркестратора."""
    task: str
    plan: list[dict]           # Список подзадач
    completed_tasks: list[int] # Индексы выполненных
    results: dict             # Результаты по агентам
    pending_approvals: list[dict]  # Ожидающие подтверждения


def orchestrator_condition(state: OrchestratorState) -> str:
    """Условие перехода в оркестраторе."""
    completed = len(state.get("completed_tasks", []))
    total = len(state.get("plan", []))
    
    if completed < total:
        return "continue"
    else:
        return "done"
```

---

## Critic паттерн

### Сниппет 5: Critic Agent

```python
# Источник: source_data/Семинар 3 AI Agent Workflow Multi-Agent Systems Multimodality.ipynb (строки 384-520)

class CriticAgent:
    """Критик: проверяет и улучшает ответы других агентов."""
    
    def __init__(self, llm):
        self.llm = llm
    
    def review(self, response: str, context: dict) -> dict:
        """Проверить ответ на качество."""
        
        prompt = f"""Оцени ответ агента по критериям:

Критерии:
1. Фактическая точность - все факты верны?
2. Полнота - дан полный ответ на запрос?
3. Формат - структурирован и понятен?
4. Вежливость - соблюдены нормы общения?

Контекст запроса: {context.get('query')}
Ответ агента: {response}

ВерниJSON:
{{
  "approved": true/false,
  "score": 0-10,
  "issues": ["список проблем"],
  "suggestions": ["как улучшить"]
}}
"""
        
        result = self.llm.invoke(prompt)
        return json.loads(result.content)


class GeneratorWithCritic:
    """Генератор с итеративным улучшением через критика."""
    
    def __init__(self, generator_llm, critic_llm):
        self.generator = generator_llm
        self.critic = CriticAgent(critic_llm)
    
    def generate_with_refinement(self, query: str, max_iterations: int = 3) -> str:
        """Генерировать ответ с итеративным улучшением."""
        
        context = {"query": query}
        
        for i in range(max_iterations):
            # Генерация
            response = self.generator.invoke(query)
            
            # Критика
            review = self.critic.review(response, context)
            
            if review["approved"]:
                return response
            
            if i == max_iterations - 1:
                # Достигнут лимит итераций
                break
            
            # Улучшаем на основе критики
            improvements = "\n".join(review["suggestions"])
            query = f"{query}\n\nУлучши на основе:\n{improvements}"
        
        return response  # Возвращаем последний вариант
```

### Сниппет 6: Critic для code generation

```python
# Источник: source_data/Семинар 3 AI Agent Workflow Multi-Agent Systems Multimodality.ipynb (строки 384-520)

class CodeCritic:
    """Критик для кода."""
    
    def review_code(self, code: str, task: str) -> dict:
        """Проверить сгенерированный код."""
        
        prompt = f"""Проверь код на корректность:

Задача: {task}

Код:
```python
{code}
```

Критерии:
1. Синтаксис - код компилируется?
2. Логика - решает задачу?
3. Безопасность - нет уязвимостей?
4. Эффективность - оптимальный алгоритм?

ВерниJSON:
{{
  "approved": bool,
  "bugs": ["найденные баги"],
  "security_issues": ["проблемы безопасности"],
  "optimization": ["suggestions"]
}}
"""
        
        result = self.llm.invoke(prompt)
        return json.loads(result.content)
```

---

## Специализированные агенты

### Сниппет 7: Агент booking

```python
# Источник: source_data/Семинар 3 AI Agent Workflow Multi-Agent Systems Multimodality.ipynb (строки 384-520)

class BookingAgent:
    """Агент для бронирования."""
    
    def __init__(self, tools: list):
        self.tools = tools
        self.prompt = """Ты агент для бронирования билетов.

Инструменты:
- search_flights: поиск рейсов
- book_flight: бронирование (требует подтверждения)
- get_booking: получить бронь
- cancel_booking: отменить бронь
- update_booking: изменить бронь

Процесс бронирования:
1. Пользователь указывает: рейс, дата, пассажиры
2. Подтверди детали с пользователем
3. Вызови book_flight
4. Верни подтверждение с ID бронирования

ВНИМАНИЕ:
- Всегда запрашивай подтверждение перед бронированием
- Проверяй данные пассажиров (имя, паспорт)
- Предупреждай о политике отмены
"""
    
    def handle_booking_request(self, query: str) -> dict:
        # Извлечение параметров бронирования
        # Вызов tools
        # Возврат результата
        pass
```

### Сниппет 8: Агент policy

```python
# Источник: source_data/Семинар 3 AI Agent Workflow Multi-Agent Systems Multimodality.ipynb (строки 384-520)

class PolicyAgent:
    """Агент для работы с политиками авиакомпании."""
    
    def __init__(self, policy_retriever):
        self.retriever = policy_retriever
    
    def answer_policy_question(self, query: str) -> str:
        """Ответить на вопрос о политике."""
        
        # Поиск релевантных политик
        policies = self.retriever.search(query)
        
        # Генерация ответа
        prompt = f"""Ответь на вопрос используя политики авиакомпании.

Вопрос: {query}

Релевантные политики:
{policies}

Инструкции:
1. Дай точный ответ на основе политик
2. Если вопрос не покрыт политиками - скажи об этом
3. При необходимости сошлися на конкретный пункт
"""
        
        return self.llm.invoke(prompt)
```

### Сниппет 9: Агент complaint

```python
# Источник: source_data/Семинар 3 AI Agent Workflow Multi-Agent Systems Multimodality.ipynb (строки 384-520)

class ComplaintAgent:
    """Агент для обработки жалоб."""
    
    def __init__(self, escalation_manager):
        self.escalation = escalation_manager
    
    def handle_complaint(self, complaint: str, user_context: dict) -> str:
        """Обработать жалобу."""
        
        # Классификация жалобы
        type = self.classify_complaint(complaint)
        
        if type == "simple":
            # Простая жалоба - стандартный ответ
            return self.standard_response(complaint)
        
        elif type == "complex":
            # Сложная жалоба - требует эскалации
            escalation_msg = self.escalation.format_escalation(
                complaint, user_context
            )
            return escalation_msg
        
        else:
            # Автоматическое решение
            return self.auto_resolve(complaint, user_context)
    
    def classify_complaint(self, complaint: str) -> str:
        """Классифицировать тип жалобы."""
        # Простая классификация
        low_complex = ["задержка", "проверка", "информация"]
        high_complex = ["компенсация", "юрист", "суд", "возврат"]
        
        if any(x in complaint.lower() for x in high_complex):
            return "complex"
        elif any(x in complaint.lower() for x in low_complex):
            return "simple"
        return "auto"
```

### Сниппет 10: Агент handoff

```python
# Источник: source_data/Семинар 3 AI Agent Workflow Multi-Agent Systems Multimodality.ipynb (строки 384-520)

class HandoffAgent:
    """Агент для передачи на оператора."""
    
    def should_handoff(self, query: str, context: dict) -> bool:
        """Определить, когда нужна передача оператору."""
        
        # Эскалация по определенным триггерам
        handoff_triggers = [
            "оператор",
            "менеджер",
            "руководитель",
            "компенсация",
            "суд",
            "юрист",
        ]
        
        query_lower = query.lower()
        for trigger in handoff_triggers:
            if trigger in query_lower:
                return True
        
        # Также: количество итераций превышено
        if context.get("iteration_count", 0) > 5:
            return True
        
        # Слишком много неудачных попыток
        if context.get("failed_attempts", 0) > 3:
            return True
        
        return False
    
    def prepare_handoff(self, query: str, history: list, context: dict) -> str:
        """Подготовить передачу оператору."""
        
        summary = self.summarize_conversation(history)
        
        return f"""ЗАПРОС НА ПЕРЕДАЧУ ОПЕРАТОРУ

Причина: требуется участие оператора
История:
{summary}

Последний контекст: {context}
"""
```

---

## Практический пример: Полная MAS архитектура

```python
# Источник: source_data/Семинар 3 AI Agent Workflow Multi-Agent Systems Multimodality.ipynb (строки 384-520)

def create_airline_mas() -> StateGraph:
    """Создание многоагентной системы для авиалиний."""
    
    class AirlineMASState(TypedDict):
        messages: list
        current_agent: str
        results: dict
    
    graph = StateGraph(AirlineMASState)
    
    # Создание агентов
    agents = {
        "classifier": IntentClassifier(),
        "searcher": FlightSearchAgent(tools=[search_flights, get_flight_details]),
        "booker": BookingAgent(tools=[book_flight, update_booking, cancel_booking]),
        "policy": PolicyAgent(retriever=policy_retriever),
        "complaint": ComplaintAgent(escalation_manager=escalation),
        "handoff": HandoffAgent(),
    }
    
    # Маршрутизация
    def route_by_intent(state: AirlineMASState) -> str:
        intent = state.get("intent", "unknown")
        
        intent_to_agent = {
            "search_flights": "searcher",
            "book_flight": "booker",
            "get_booking": "booker",
            "cancel_booking": "booker",
            "policy_question": "policy",
            "complaint": "complaint",
            "operator_request": "handoff",
        }
        
        return intent_to_agent.get(intent, "handoff")
    
    # Добавляем узлы
    graph.add_node("classify", classify_intent)
    
    for name, agent in agents.items():
        graph.add_node(name, agent.invoke)
    
    # Ребра
    graph.add_edge("__start__", "classify")
    graph.add_conditional_edges("classify", route_by_intent, list(agents.keys()))
    
    # Все агенты → финальный узел
    for name in agents.keys():
        graph.add_edge(name, "__end__")
    
    return graph.compile()


# Полная архитектура MAS:
#
#                    ┌──────────────┐
#                    │   CLASSIFY   │
#                    └──────┬───────┘
#                           │
#         ┌─────────┬───────┬─┴───────┬─────────┬─────────┐
#         ▼         ▼       ▼         ▼         ▼         ▼
#    ┌────────┐ ┌──────┐ ┌──────┐ ┌──────┐ ┌────────┐
#    │SEARCHER│ │BOOKER│ │POLICY│ │COMPL │ │HANDOFF │
#    └────────┘ └──────┘ └──────┘ └──────┘ └────────┘
#         │         │       │         │         │
#         └─────────┴───────┴─────────┴─────────┘
#                           │
#                    ┌──────▼───────┐
#                    │   RESPONSE  │
#                    └─────────────┘
```

---

## Диаграмма: Взаимодействие агентов

```
┌─────────────────────────────────────────────────────────────────────┐
│                  INTER-AGENT COMMUNICATION           │
└─────────────────────────────────────────────────────────────────────┘

                    ┌─────────────────────┐
                    │      SUPERVISOR      │
                    │    (координация)    │
                    └──────────┬──────────┘
                               │
         ┌──────────────────────┼──────────────────────┐
         │                      │                      │
         ▼                      ▼                      ▼
┌─────────────┐      ┌─────────────┐      ┌─────────────┐
│   AGENT 1   │      │   AGENT 2   │      │   AGENT 3   │
│ (searcher)  │      │  (booker)   │      │  (policy)   │
│             │      │             │      │             │
│ ──────────  │      │ ──────────  │      │ ──────────  │
│ Результат: │      │   Вход:    │      │   Вход:    │
│ flights[]  │ ──▶  │ selected   │ ──▶  │ policy_q   │
└─────────────┘      │   flight   │      │             │
                    └─────────────┘      └─────────────┘

         ◀─────────────────── │ ◀──────────────────
                               │
                    ┌──────────┴──────────┐
                    │   AGGREGATOR       │
                    │ (объединение)     │
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │    FINAL RESPONSE  │
                    └─────────────────────┘
```

---

## Источники данных

| Файл | Строки | Содержание |
|------|--------|-------------|
| `Семинар 3 AI Agent Workflow...` | 384-520 | Supervisor, Coordinator, Critic паттерны |
| `Семинар 3 AI Agent Workflow...` | 384-520 | FlightSearchAgent, BookingAgent |
| `Семинар 3 AI Agent Workflow...` | 384-520 | PolicyAgent, ComplaintAgent |
| `Семинар 3 AI Agent Workflow...` | 384-520 | MAS архитектура |

---

## Следующий шаг

→ [Оценка агентов](05-evaluation.md)

## Дополнительные ресурсы

- LangGraph: https://langchain-ai.github.io/langgraph
- MAS patterns: https://github.com/anyscale/multi-agent-examples