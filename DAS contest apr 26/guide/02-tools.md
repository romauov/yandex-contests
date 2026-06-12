# 2. Инструменты и Tool Calling

## Введение

Инструменты (Tools) позволяют LLM взаимодействовать с внешним миром — базами данных, API, файловыми системами. Без инструментов LLM может только генерировать текст.

## Как работает Tool Calling

```
                    ┌──────────────────────────────────┐
                    │          LLM ВЫЗЫВАЕТ               │
                    │        ИНСТРУМЕНТ                   │
                    └─────────────────┬──────────────────┘
                                      │
                                      ▼
                         ┌─────────────────────┐
                         │  JSON с именем       │
                         │  инструмента и        │
                         │  аргументами         │
                         └─────────┬───────────┘
                                   │
                                   ▼
                         ┌─────────────────────┐
                         │   СИСТЕМА           │
                         │   ВЫПОЛНЯЕТ         │
                         │   ИНСТРУМЕНТ        │
                         └─────────┬───────────┘
                                   │
                                   ▼
                         ┌─────────────────────┐
                         │   РЕЗУЛЬТАТ        │
                         │   ВОЗВРАЩАЕТСЯ     │
                         │   LLM              │
                         └─────────────────────┘
```

---

## Создание инструментов

### Сниппет 1: Базовый инструмент с декоратором

```python
# Источник: source_data/Лекция 1.2 Tools. MCP.ipynb (строки 839-842)

from langchain_core.tools import tool

@tool
def multiply(a: int, b: int) -> int:
    """Умножить два целых числа.
    
    Аргументы:
        a: Первое число
        b: Второе число
    
    Возвращает:
        Произведение a * b
    """
    return a * b
```

### Сниппет 2: Инструмент с документацией (авиабилеты)

```python
# Источник: source_data/Семинар 3 (строки 253-275)

@tool
def search_flights(origin: str, destination: str, date: str) -> str:
    """Поиск рейсов между двумя городами.

    Аргументы:
        origin: Город отправления (например, "Moscow", "SVO")
        destination: Город прибытия (например, "Paris", "CDG")  
        date: Дата в формате YYYY-MM-DD

    Возвращает:
        JSON строка со списком найденных рейсов
    """
    results = [
        flight for flight in FLIGHTS_DB
        if origin.lower().strip() in flight['departure'].lower()
        and destination.lower().strip() in flight['arrival'].lower()
        and flight['date'] == date
    ]

    if not results:
        return json.dumps({
            'status': 'no_results',
            'message': f'Рейсы {origin} → {destination} на {date} не найдены'
        })

    return json.dumps({'status': 'success', 'count': len(results), 'flights': results})
```

### Сниппет 3: Инструмент с валидацией через Pydantic

```python
# Источник: source_data/Семинар 2 (строки 1731-1769)

from pydantic import BaseModel, field_validator
from typing import Optional

class BookingRequest(BaseModel):
    """Валидированная схема запроса на бронирование.
    
    Pydantic автоматически валидирует все аргументы
    перед вызовом функции.
    """
    flight_id: str
    """ID рейса из результатов search_flights"""

    passenger_name: str
    """Полное имя пассажира"""

    email: str
    """Email для подтверждения бронирования"""

    passport: str
    """Номер паспорта"""

    seat_preference: Optional[str] = None
    """Предпочтение по месту (например, 'window', 'aisle')"""

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str) -> str:
        if "@" not in v or "." not in v.split("@")[-1]:
            raise ValueError("Неверный формат email")
        return v.lower().strip()

    @field_validator("flight_id")
    @classmethod
    def validate_flight_id(cls, v: str) -> str:
        flight_ids = [f["flight_id"] for f in FLIGHTS]
        if v not in flight_ids:
            raise ValueError(f"Неизвестный flight_id '{v}'")
        return v


@tool(args_schema=BookingRequest)
def book_flight(
    flight_id: str,
    passenger_name: str,
    email: str,
    passport: str,
    seat_preference: Optional[str] = None,
) -> str:
    """Забронировать рейс для пассажира.
    
    Pydantic валидирует все аргументы перед вызовом.
    Если email или паспорт отсутствуют в профиле, запросите их.
    """
    # Аргументы уже валидированы BookingRequest
    # Выполнение бронирования
    pass
```

### Сниппет 4: Инструмент с БД

```python
# Источник: source_data/Семинар 3 (строки 278-290)

@tool
def get_flight_details(flight_number: str) -> str:
    """Получить детали конкретного рейса.

    Аргументы:
        flight_number: Номер рейса (например, 'SU2454')

    Возвращает:
        JSON строка с деталями рейса или сообщение об ошибке
    """
    for flight in FLIGHTS_DB:
        if flight['flight_number'].upper() == flight_number.upper():
            return json.dumps({'status': 'success', 'flight': flight})

    return json.dumps({'status': 'error', 
                     'message': f'Рейс {flight_number} не найден'})
```

### Сниппет 5: Инструмент с изменением состояния

```python
# Источник: source_data/Семинар 3 (строки 323-371)

@tool
def update_booking(booking_id: str, new_flight_number: str, new_date: str) -> str:
    """Изменить бронирование: перебронировать на другой рейс.

    Аргументы:
        booking_id: ID бронирования (например, 'BK-789')
        new_flight_number: Новый номер рейса
        new_date: Новая дата в формате YYYY-MM-DD
    
    Возвращает:
        JSON строка с результатом перебронирования
    """
    # Получаем текущее бронирование
    booking = BOOKINGS_DB.get(booking_id)
    if not booking:
        return json.dumps({'status': 'error', 
                         'message': f'Бронирование {booking_id} не найдено'})

    # Ищем новый рейс
    new_flight = None
    for f in FLIGHTS_DB:
        if f['flight_number'].upper() == new_flight_number.upper() and f['date'] == new_date:
            new_flight = f
            break

    if not new_flight:
        return json.dumps({'status': 'error',
                         'message': f'Рейс {new_flight_number} на {new_date} не найден'})

    # Проверка класса
    if booking['class'] != new_flight['class']:
        return json.dumps({
            'status': 'error',
            'message': f'Несовпадение класса: бронь {booking["class"]}, '
                      f'рейс {new_flight["class"]}. Политика: только тот же класс.'
        })

    # Выполняем изменение
    updated = dict(booking)
    updated['flight_number'] = new_flight_number
    updated['date'] = new_date
    updated['status'] = 'rebooked'
    BOOKINGS_DB[booking_id] = updated

    # Применяем сбору за перебронирование
    rebooking_fee = POLICIES_DB['rebooking']['fee']

    return json.dumps({
        'status': 'success',
        'message': f'Бронирование {booking_id} перебронировано на {new_flight_number} на {new_date}',
        'fee_applied': rebooking_fee,
        'updated_booking': updated,
    })
```

### Сниппет 6: Wrapping функций вручную

```python
# Источник: source_data/Лекция 1.2 Tools. MCP.ipynb (строки 565-591)

import inspect

def wrap_tool(func):
    """Декоратор для автоматического создания инструмента из функции.
    
    Читает сигнатуру функции, извлекает типы аргументов,
    возвращаемый тип, использует docstring как описание.
    """
    sig = inspect.signature(func)

    # Аргументы
    arguments = []
    for p in sig.parameters.values():
        ann = p.annotation
        if ann is inspect._empty:
            ann_name = "Any"
        else:
            ann_name = getattr(ann, "__name__", str(ann))
        arguments.append((p.name, ann_name))

    # Возвращаемый тип
    ret = sig.return_annotation
    if ret is inspect._empty:
        outputs = "Any"
    else:
        outputs = getattr(ret, "__name__", str(ret))

    description = (func.__doc__ or "Описание не предоставлено").strip()
    name = func.__name__

    return Tool(name, description, func, arguments, outputs)


@wrap_tool
def multiply_tool(a: int, b: int) -> int:
    """Умножить два целых числа и вернуть результат."""
    return a * b
```

---

## MCP (Model Context Protocol)

### Что такое MCP

MCP — стандартизированный протокол для подключения инструментов к агентам. Обеспечивает:
- Единообразное описание инструментов
- Автоматическую валидацию аргументов
- Типизированные ответы

### Пример MCP-подобного инструмента

```python
# Источник: source_data/Семинар 2 (строки 1731-1769)

from pydantic import BaseModel

class FlightSearchInput(BaseModel):
    """Входные данные для поиска рейсов (MCP схема)."""
    origin: str
    destination: str
    date: str

@tool(args_schema=FlightSearchInput)
def search_flights_mcp(origin: str, destination: str, date: str) -> str:
    """Поиск рейсов (MCP версия)."""
    pass
```

---

## Лучшие практики

### 1. Подробные docstrings

```python
@tool
def search_flights(origin: str, destination: str, date: str) -> str:
    """Поиск доступных рейсов между двумя городами.
    
    Выполняет поиск по базе рейсов авиакомпании.
    
    Аргументы:
        origin: Город отправления. Принимает как полное название 
                (например, "Moscow"), так и код аэропорта ("SVO").
        destination: Город прибытия. Аналогично origin.
        date: Дата вылета в формате YYYY-MM-DD.
               Например, "2026-04-16" для 16 апреля 2026.
    
    Возвращает:
        JSON строка со статусом и списком рейсов.
        Если рейсы найдены: {"status": "success", "count": N, "flights": [...]}
        Если не найдены: {"status": "no_results", "message": "..."}
    
    Примеры:
        >>> search_flights("Moscow", "Paris", "2026-04-16")
        >>> search_flights("SVO", "CDG", "2026-04-15")
    """
    pass
```

### 2. Возврат структурированных данных

```python
# ПЛОХО: возврат текста
def bad_search_flights(...):
    return "Рейс SU2454: вылет 08:00, прилет 11:30, цена $350"

# ХОРОШО: возврат JSON
def good_search_flights(...):
    return json.dumps({
        'status': 'success',
        'flight': {
            'number': 'SU2454',
            'departure': '08:00',
            'arrival': '11:30',
            'price': 350
        }
    })
```

### 3. Обработка ошибок

```python
@tool
def get_booking(booking_id: str) -> str:
    """Получить бронирование по ID."""
    booking = BOOKINGS_DB.get(booking_id)
    
    if not booking:
        return json.dumps({
            'status': 'error',
            'message': f'Бронирование "{booking_id}" не найдено. '
                       f'Проверьте ID и попробуйте снова.'
        })
    
    return json.dumps({'status': 'success', 'booking': booking})
```

### 4. Один инструмент = одна задача

```python
# ПЛОХО: инструмент делает слишком много
@tool
def search_and_book(origin, destination, date):
    # Поиск + сразу бронирование = слишком много ответственности
    pass

# ХОРОШО: разделение ответственности
@tool  
def search_flights(origin, destination, date):
    """Только поиск рейсов."""
    pass

@tool
def book_flight(flight_id, passenger_data):
    """Только бронирование (отдельный вызов)."""
    pass
```

---

## Диаграмма: Жизненный цикл инструмента

```
┌─────────────────────────────────────────────────────────────┐
│                  ВЫЗОВ АГЕНТА                           │
└─────────────────────┬───────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│           ВАЛИДАЦИЯ АРГУМЕНТОВ                         │
│         (Pydantic schema или встроенная)                │
└─────────────────────┬───────────────────────────────────┘
                      │
           ┌─────────┴─────────┐
           ▼                   ▼
    Валидация OK        Ошибка
           │                   │
           ▼                   ▼
┌─────────────────────────────────────────────────────────────┐
│              ИСПОЛНЕНИЕ ФУНКЦИИ                          │
│         (обращение к БД, API, вычисления)                │
└─────────────────────┬───────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│           ФОРМИРОВАНИЕ ОТВЕТА                           │
│         (JSON с статусом и данными)                      │
└─────────────────────┬───────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│              ВОЗВРАТ LLM                                │
│    (ToolMessage с результатом)                          │
└─────────────────────────────────────────────────────────────┘
```

---

## Источники данных

| Файл | Строки | Содержание |
|------|--------|-------------|
| `Лекция 1.2 Tools. MCP.ipynb` | 839-842 | Базовый @tool декоратор |
| `Лекция 1.2 Tools. MCP.ipynb` | 565-591 | Функция wrap_tool |
| `Семинар 3` | 253-275 | Инструменты для airline agent |
| `Семинар 3` | 278-290 | get_flight_details |
| `Семинар 3` | 323-371 | update_booking с изменением состояния |
| `Семинар 2` | 1731-1769 | Pydantic валидация с BookingRequest |

---

## Следующий шаг

→ [Память и Guardrails](03-memory-guardrails.md)

## Дополнительные ресурсы

- LangChain Tools: https://python.langchain.com/docs/how_to/tool_calling
- Pydantic Models: https://docs.pydantic.dev/