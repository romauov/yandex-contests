# 1. Введение в AI Agents

## Введение

AI Agent — автономная система, использующая LLM для рассуждения и действий. В отличие от простого LLM, агент может взаимодействовать с внешним миром через инструменты.

## Agent Loop (TAO)

Цикл работы агента: **Thought → Action → Observation**

```
                    ┌─────────────────────────────────────────────┐
                    │              USER QUERY                      │
                    └─────────────────────┬───────────────────────┘
                                          ▼
                    ┌─────────────────────────────────────────────┐
                    │                 THOUGHT                    │
                    │    LLM анализирует запрос и планирует     │
                    └─────────────────────┬───────────────────────┘
                                          ▼
                    ┌─────────────────────────────────────────────┐
                    │                 ACTION                     │
                    │    Вызов инструмента (tool call)         │
                    └─────────────────────┬───────────────────────┘
                                          ▼
                    ┌─────────────────────────────────────────────┐
                    │              OBSERVATION                    │
                    │    Результат передаётся обратно в LLM      │
                    └─────────────────────┬───────────────────────┘
                                          │
                                          ▼
                                 (повтор до завершения)
```

## Компоненты Agent системы

```
┌─────────────────────────────────────────────────────────────┐
│                      USER QUERY                            │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                    SYSTEM PROMPT                            │
│  (инструкции, правила, контекст)                           │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌──────────────��──────────────────────────────────────────────┐
│                    LLM + TOOLS                              │
│  ┌──────────────┐    ┌──────────────┐    ┌────────────┐   │
│  │   Reasoning  │───▶│   Tool Call  │───▶│  Execute   │   │
│  │     (LLM)    │    │   (Action)  │    │    (API)   │   │
│  └──────────────┘    └──────────────┘    └────────────┘   │
│         ▲                                              │    │
│         │           OBSERVATION                          │    │
│         └──────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────┘
```

---

## Базовый ReAct Agent

### Сниппет 1: Определение инструментов

```python
# Источник: source_data/Семинар 3 (строки 253-275)

from langchain_core.tools import tool

@tool
def search_flights(origin: str, destination: str, date: str) -> str:
    """Поиск рейсов между двумя городами.

    Аргументы:
        origin: Город отправления (например, "Moscow")
        destination: Город прибытия (например, "Paris")  
        date: Дата в формате YYYY-MM-DD

    Возвращает:
        JSON строка с найденными рейсами
    """
    results = [
        flight for flight in FLIGHTS_DB
        if origin.lower().strip() in flight['departure'].lower()
        and destination.lower().strip() in flight['arrival'].lower()
        and flight['date'] == date
    ]
    
    if not results:
        return json.dumps({'status': 'no_results', 
                          'message': f'Рейсы {origin} → {destination} на {date} не найдены'})
    
    return json.dumps({'status': 'success', 'count': len(results), 'flights': results})
```

### Сниппет 2: Определение инструментов (продолжение)

```python
# Источник: source_data/Семинар 3 (строки 253-275)

@tool
def get_flight_details(flight_number: str) -> str:
    """Получить детали конкретного рейса.

    Аргументы:
        flight_number: Номер рейса (например, 'SU2454')

    Возвращает:
        JSON строка с деталями рейса
    """
    for flight in FLIGHTS_DB:
        if flight['flight_number'].upper() == flight_number.upper():
            return json.dumps({'status': 'success', 'flight': flight})
    
    return json.dumps({'status': 'error', 'message': f'Рейс {flight_number} не найден'})

@tool
def get_booking(booking_id: str) -> str:
    """Получить информацию о бронировании.

    Аргументы:
        booking_id: Идентификатор бронирования (например, 'BK-789')

    Возвращает:
        JSON строка с данными бронирования
    """
    booking = BOOKINGS_DB.get(booking_id)
    if booking:
        return json.dumps({'status': 'success', 'booking': booking})
    
    return json.dumps({'status': 'error', 'message': f'Бронирование {booking_id} не найдено'})

@tool
def get_policy(policy_type: str) -> str:
    """Получить политику авиакомпании.

    Аргументы:
        policy_type: Тип политики ('rebooking', 'cancellation', 'baggage')

    Возвращает:
        JSON строка с текстом политики
    """
    policy = POLICIES_DB.get(policy_type.lower().strip())
    if policy:
        return json.dumps({'status': 'success', 'policy_type': policy_type, 'policy': policy})
    
    return json.dumps({
        'status': 'error',
        'message': f"Политика '{policy_type}' не найдена. Доступны: {list(POLICIES_DB.keys())}"
    })

@tool  
def update_booking(booking_id: str, new_flight_number: str, new_date: str) -> str:
    """Изменить бронирование (перебронировать рейс).

    Аргументы:
        booking_id: ID бронирования
        new_flight_number: Новый номер рейса
        new_date: Новая дата в формате YYYY-MM-DD
    """
    # Логика перебронирования
    pass

# Все инструменты
ALL_TOOLS = [search_flights, get_flight_details, get_booking, get_policy, update_booking]
```

### Сниппет 3: System Prompt

```python
# Источник: source_data/Семинар 3 (строки 410-434)

REACT_SYSTEM_PROMPT = """Вы агент поддержки авиакомпании.

Следуй циклу TAO:
THOUGHT: Проанализируй запрос, спланируй шаги
ACTION: Вызови подходящий инструмент
OBSERVATION: Проанализируй результат

Доступные инструменты:
- search_flights: поиск рейсов по маршруту и дате
- get_flight_details: детали конкретного рейса
- get_booking: информация о бронировании
- get_policy: политики авиакомпании (перебронирование, отмена, багаж)
- update_booking: изменить бронирование

ВАЖНО:
- Вызывай только ОДИН инструмент за раз
- После получения результата проанализируй его, затем реши следующий шаг
- Всегда проверяй политики (get_policy) перед изменением бронирования
- Не выдумывай информацию — используй только данные из инструментов
- Спрашивай подтверждение пользователя перед изменением бронирования
- Будь вежлив и полезен
"""
```

### Сниппет 4: Создание ReAct Agent

```python
# Источник: source_data/Семинар 3 (строки 460-520)

from typing import List
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages

def create_react_agent(tools_list=None, system_prompt=None):
    """Создание ReAct агента с заданными инструментами.
    
    Включает явный шаг THOUGHT: если модель вызывает инструмент
    без текста рассуждения, делаем дополнительный вызов LLM
    для извлечения рассуждения.
    """
    if tools_list is None:
        tools_list = ALL_TOOLS
    if system_prompt is None:
        system_prompt = REACT_SYSTEM_PROMPT

    #Привязка инструментов к LLM
    #parallel_tool_calls=False заставляет модель вызывать один инструмент за раз,
    #делая цикл TAO явным: Thought → Action → Observation → Thought → ...
    llm_with_tools = llm.bind_tools(tools_list, parallel_tool_calls=False)

    def agent_node(state):
        messages = state['messages']
        
        # Добавляем system prompt если его нет
        if not any(isinstance(msg, SystemMessage) for msg in messages):
            messages = [SystemMessage(content=system_prompt)] + messages
        
        response = llm_with_tools.invoke(messages)

        # Если есть tool_calls но нет content, делаем дополнительный вызов
        # для извлечения рассуждения (THOUGHT)
        if response.tool_calls and not response.content:
            tool_info = ', '.join(tc['name'] for tc in response.tool_calls)
            thought = llm.invoke(
                messages + [
                    HumanMessage(
                        content=f'Вы вызвали: {tool_info}. '
                        'Объясните одним предложением почему это правильный следующий шаг.'
                    )
                ]
            )
            response.content = thought.content

        return {'messages': [response]}

    def should_continue(state):
        last_message = state['messages'][-1]
        if last_message.tool_calls:
            return 'tools'
        return END

    # Сборка графа
    workflow = StateGraph(MessagesState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", ToolNode(tools_list))

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    workflow.add_edge("tools", "agent")

    return workflow.compile()

# Создание агента
react_agent = create_react_agent()
```

### Сниппет 5: Визуализация TAO цикла

```python
# Источник: source_data/Семинар 3 (строки 530-568)

def run_and_trace(agent, query: str):
    """Запуск агента с визуализацией каждого шага TAO цикла."""
    print(f'User: {query}')
    print('=' * 60)

    start_time = time.time()
    result = agent.invoke({'messages': [HumanMessage(content=query)]})
    elapsed = time.time() - start_time

    tao_steps = []
    tool_count = 0
    step_num = 0
    
    for msg in result['messages']:
        msg_type = type(msg).__name__

        # AI message с tool calls =Thought + Action
        if msg_type == 'AIMessage' and hasattr(msg, 'tool_calls') and msg.tool_calls:
            step_num += 1
            for tc in msg.tool_calls:
                tool_count += 1
                print(f'\n--- TAO Step {step_num} ---')
                if msg.content:
                    print(f'  THOUGHT: {msg.content[:200]}')
                print(f'  ACTION:  {tc["name"]}({json.dumps(tc["args"])})')
            tao_steps.append(step_num)

        # Tool message = Observation
        elif msg_type == 'ToolMessage':
            content_preview = msg.content[:150] if len(msg.content) > 150 else msg.content
            print(f'  OBSERVE: {content_preview}')

        # Final Answer
        elif msg_type == 'AIMessage' and not getattr(msg, 'tool_calls', None):
            if msg.content and msg != result['messages'][0]:
                print('\n--- Final Answer ---')
                print(f'  {msg.content[:500]}')

    print(f'\n{"=" * 60}')
    print(f'TAO cycles: {step_num} | Tool calls: {tool_count} | Time: {elapsed:.2f}s')

    return result, tao_steps
```

### Сниппет 6: Пример использования

```python
# Источник: source_data/Семинар 3 (строки 580-620)

# Тест 1: Простой поиск рейсов
result1, steps1 = run_and_trace(
    react_agent,
    'Find flights from Moscow to Paris on April 16, 2026'
)

# Вывод:
# User: Find flights from Moscow to Paris on April 16, 2026
# ============================================================
# --- TAO Step 1 ---
#   THOUGHT: Я найду доступные рейсы из Москвы в Париж на указанную дату.
#   ACTION:  search_flights({"origin": "Moscow", "destination": "Paris", "date": "2026-04-16"})
#   OBSERVE: {"status": "success", "count": 2, "flights": [...]}
# --- Final Answer ---
#   Найдено 2 рейса: SU2456 (14:00, $370), AF1147 (19:20, $420)
# ============================================================
# TAO cycles: 1 | Tool calls: 1 | Time: 4.40s
```

### Сниппет 7: Пример с множественными шагами

```python
# Источник: source_data/Семинар 3 (строки 658-667)

# Тест 2: Многошаговый запрос (rebooking)
result2, steps2 = run_and_trace(
    react_agent,
    'I have booking BK-789. Look up my booking details, find flights on the same route for April 16, 2026, and check the rebooking policy.'
)

# Вывод показывает 3 последовательных шага:
# TAO Step 1: get_booking (получить данные брони)
# TAO Step 2: search_flights (найти рейсы)
# TAO Step 3: get_policy (проверить политику)
# Final Answer: сводка с данными из всех трех источников
```

### Сниппет 8: Benchmark архитектур

```python
# Источник: source_data/Семинар 3 (строки 1580-1620)

# Тестовые запросы разной сложности
TEST_QUERIES = [
    {
        'query': 'What are the baggage rules for economy class?',
        'complexity': 'simple',
        'expected_tools': ['get_policy'],
    },
    {
        'query': 'I have booking BK-789. Should I cancel or rebook to April 16?',
        'complexity': 'multi-domain',
        'expected_tools': ['get_booking', 'get_policy', 'get_policy', 'search_flights'],
    },
    {
        'query': 'I have booking BK-789 (economy). Latest flight April 16, total cost?',
        'complexity': 'tricky',
        'expected_tools': ['get_booking', 'get_policy', 'search_flights'],
    },
]

# Функция оценки по фактам
EXPECTED_FACTS = {
    'simple': [
        (r'23', '23 kg included'),
        (r'\$5|5.{0,5}kg|5.{0,5}per', '$5/kg extra fee'),
        (r'oversize|over.size|\$25|25.{0,10}(bag|lug|charg)', 'Oversize baggage ($25)'),
    ],
    'multi-domain': [
        (r'\$60|60.{0,10}(fee|cancel|charg)|cancellation.{0,15}(fee|\$|60)', 'Cancellation fee ($60)'),
        (r'80\s*%|80\s*percent|eighty.{0,5}percent', '80% refund'),
        (r'\$40|40.{0,10}(fee|rebook|charg)|rebooking.{0,15}(fee|\$|40)', 'Rebooking fee ($40)'),
    ],
}
```

---

## Практический пример: Airline Agent

### База данных авиакомпании

```python
# Источник: source_data/Семинар 3 (строки 123-235)

FLIGHTS_DB = [
    {
        'flight_number': 'SU2454',
        'departure': 'Moscow (SVO)',
        'arrival': 'Paris (CDG)',
        'departure_time': '08:00',
        'arrival_time': '11:30',
        'date': '2026-04-15',
        'price': 350,
        'available_seats': 15,
        'aircraft': 'Boeing 737',
        'class': 'economy',
    },
    # ... еще рейсы
]

BOOKINGS_DB = {
    'BK-789': {
        'booking_id': 'BK-789',
        'user_id': 'U-1234',
        'flight_number': 'SU2454',
        'passenger_name': 'Ivan Petrov',
        'contact_email': 'ivan@example.com',
        'date': '2026-04-15',
        'class': 'economy',
        'status': 'confirmed',
    },
    'BK-456': {
        'booking_id': 'BK-456',
        'user_id': 'U-5678',
        'flight_number': 'AF1147',
        'passenger_name': 'Anna Smith',
        'contact_email': 'anna@example.com',
        'date': '2026-04-16',
        'class': 'business',
        'status': 'confirmed',
    },
}

POLICIES_DB = {
    'rebooking': {
        'allowed': True,
        'fee': 40,
        'restrictions': 'same class only',
        'deadline_hours': 24,
        'description': 'Перебронирование доступно не позднее 24 часов до вылета. Только в том же классе. Плата $40.',
    },
    'cancellation': {
        'allowed': True,
        'fee': 60,
        'refund_percent': 80,
        'deadline_hours': 48,
        'description': 'Отмена доступна не позднее 48 часов до вылета. Возврат 80%. Плата $60.',
    },
    'baggage': {
        'economy': {'included_kg': 23, 'extra_per_kg': 5},
        'business': {'included_kg': 32, 'extra_per_kg': 3},
        'oversize': 'Багаж сверх нормы оплачивается отдельно, $25.',
    },
}
```

---

## Архитектура LangGraph

| Компонент | Назначение | Пример |
|-----------|------------|--------|
| `StateGraph` | Конструктор графа | `StateGraph(MessagesState)` |
| `add_node` | Добавление узла | `add_node("agent", agent_node)` |
| `add_edge` | Прямой переход | `add_edge("tools", "agent")` |
| `add_conditional_edges` | Условный переход | `add_conditional_edges("agent", should_continue)` |
| `tools_condition` | Стандартный роутер | Если tool_calls → "tools", иначе END |
| `ToolNode` | Выполнение инструментов | `ToolNode([search_flights])` |
| `START` | Точка входа | `add_edge(START, "agent")` |
| `END` | Конечная точка | Конец выполнения |

---

## Диаграмма архитектуры ReAct Agent

```
                    ┌──────────────────┐
                    │     START       │
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │     agent        │ ◄── LLM + Tools
                    │   (llm_node)     │
                    └────────┬─────────┘
                             │
              ┌──────────────┴──────────────┐
              │  tools_condition             │
              │  (есть tool_calls?)         │
              └──────────────┬──────────────┘
                    │                    │
               Да │                    │ Нет
                    ▼                    ▼
         ┌──────────────────┐    ┌───────────────┐
         │     tools       │    │     END      │
         │  (ToolNode)     │
         │  [execute tool] │
         └────────┬────────┘
                  │
                  ▼
         ┌──────────────────┐
         │     agent        │ ◄── Возврат с результатом
         └──────────────────┘
```

---

## Источники данных

| Файл | Строки | Содержание |
|------|--------|-------------|
| `Семинар 3 AI Agent Workflow Multi-Agent Systems Multimodality.ipynb` | 384–520 | Базовый ReAct Agent |
| `Семинар 3` | 410–434 | ReAct System Prompt |
| `Семинар 3` | 460–520 | Функция create_react_agent |
| `Семинар 3` | 530–568 | Визуализация TAO цикла |
| `Семинар 3` | 580–620, 658–667 | Тесты с примерами вывода |
| `Семинар 3` | 123–235 | База данных авиакомпании |

---

## Следующий шаг

→ [Инструменты и Tool Calling](02-tools.md)

## Дополнительные ресурсы

- Документация LangGraph: https://langchain-ai.github.io/langgraph/
- LangChain Tools: https://python.langchain.com/docs/how_to/tool_calling