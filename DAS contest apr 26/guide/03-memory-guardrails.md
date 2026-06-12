# 3. Память и Guardrails

## Введение

Память позволяет агенту сохранять контекст между вызовами. Guardrails защищают от нежелательных ответов и действий.

## Типы памяти

```
┌─────────────────────────────────────────────────────────────────┐
│                    ТИПЫ ПАМЯТИ                           │
└─────────────────────────────────────────────────────────────────┘

       │                      │                      │
       ▼                      ▼                      ▼
┌─────────────┐      ┌─────────────┐      ┌─────────────┐
│   Working   │      │  Episodic   │      │  Semantic   │
│   Memory    │      │   Memory    │      │   Memory    │
│ (текущий    │      │  (опыт из   │      │   (факты,    │
│   контекст) │      │   прошлых   │      │   знания)    │
│             │      │  сессий)    │      │             │
└─────────────┘      └─────────────┘      └─────────────┘
       │                      │                      │
       ▼                      ▼                      ▼
  ConversationBuffer   Session History    Knowledge Graph
     Memory            Memory              / Vector DB
```

---

## Сниппет 1: ConversationBufferMemory

```python
# Источник: source_data/Семинар 2 Memory and Guardrails.ipynb (строки 1-47)

from langchain.memory import ConversationBufferMemory
from langchain_core.messages import HumanMessage, AIMessage

memory = ConversationBufferMemory(
    return_messages=True,  # Возвращать сообщения как объекты
    output_key="output",   # Ключ для вывода в state
    input_key="input",     # Ключ для ввода в state
)

# Добавление сообщений вручную (пример)
memory.chat_memory.add_user_message("Какие рейсы есть на 15 апреля?")
memory.chat_memory.add_ai_message("На 15 апреля доступны: SU2454, SU2455, SU2456")

# Сохранение состояния
state = {"input": "Показать рейсы", "output": "Вот рейсы..."}
memory.save_context(state["input"], state["output"])

# Загрузка истории
history = memory.load_memory_variables({})
print(history['history'])
# Вывод: [HumanMessage: Какие рейсы есть на 15 апреля?,
#         AIMessage: На 15 апреля доступны: SU2454...]
```

### Сниппет 2: Buffer с ограничением

```python
# Источник: source_data/Семинар 2 Memory and Guardrails.ipynb (строки 1-47)

from langchain.memory import ConversationBufferMemory

# Ограничение количества сохраняемых сообщений
memory = ConversationBufferMemory(
    return_messages=True,
    max_token_limit=2000,  # Максимум 2000 токенов (автообрезание старых)
    # или
    chat_memory=MessagesPlaceholder(
        variable_name="history",
        max_messages=5,  # Только последние 5 сообщений
    ),
)

gpt35_memory = ConversationBufferMemory(
    return_messages=True,
    max_token_limit=4000,  # GPT-3.5 имеет меньший контекст
)
# GPT-4 и o1 могут работать с большим окном
```

### Сниппет 3: Summary Memory

```python
# Источник: source_data/Семинар 2 Memory and Guardrails.ipynb (строки 1-47)

from langchain.memory import ConversationSummaryMemory
from langchain_ollama import ChatOllama

llm = ChatOllama(model="llama3.1")

memory = ConversationSummaryMemory(
    llm=llm,  # LLM для суммаризации
    return_messages=True,
    max_token_limit=1500,
)

# Автоматическая суммаризация длинных разговоров
# Вместо полного лога:
# "User: ... AI: ... User: ... AI: ..."
# Получаем:
# "Пользователь интересовался рейсами на 15 апреля. 
#  Были показаны SU2454, SU2455, SU2456 с ценами."
```

---

## RAG и HyDE

### Что такое RAG

```
                    ┌──────────────────────────────────┐
                    │           RAG                    │
                    │   Retrieval-Augmented Generation   │
                    └─────────────────┬──────────────────┘
                                      │
                                      ▼
┌───────────────────────────────────────────────────────────┐
│                   ИНДЕКСАЦИЯ                          │
│  ┌─────────┐   ┌─────────┐   ┌─────────┐              │
│  │Документ│ │Документ│ │Документ│                    │
│  │   #1   │ │   #2   │ │   #3   │                    │
│  │  ↓     │ │  ↓     │ │  ↓     │                    │
│  │  ↓     │ │  ↓     │ │  ↓     │                    │
│  │  ↓     │ │  ↓     │ │  ↓     │                    │
│  └─────────┘   └─────────┘   └─────────┘              │
│       ↓            ↓           ↓                     │
│  ┌────────────────────────────────────────┐         │
│  │        Векторное хранилище              │         │
│  │   [emb1, emb2, emb3, ..., embN]        │         │
│  └────────────────────────────────────────┘         │
└───────────────────────────────────────────────────────┘
                    │
                    ▼
┌───────────────────────────────────────────────────────────┐
│                   ПОИСК                                   │
│  Query: "политика багажа"  →  embedding_query           │
│                        ↓                                  │
│  Похожие векторы → Документ #N с score=0.89              │
└───────────────────────────────────────────────────────┘
                    │
                    ▼
┌────���─��────────────────────────────────────────────────────┐
│              LLM + КОНТЕКСТ                               │
│  "Вот политика багажа авиакомпании:                      │
│   • Ручная кладь: 1 место до 10кг                        │
│   • Багаж: 2 места до 23кг ..."                          │
└───────────────────────────────────────────────────────────┘
```

### Сниппет 4: Простой RAG

```python
# Источник: source_data/Семинар 2 Memory and Guardrails.ipynb (строки 1619-1712)

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# Загрузка документов
loader = TextLoader("data/airline_policies.txt")
docs = loader.load()

# Создание эмбеддингов (используем локальную модель)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# Векторное хранилище
vectorstore = FAISS.from_documents(docs, embeddings)

# Индексация
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}  # Топ-3 результата
)

# Использование в цепочке
rag_chain = (
    {"context": retriever, "question": lambda x: x}
    | prompt_rag
    | llm
)
```

### Сниппет 5: HyDE (Hypothetical Document Embedding)

```python
# Источник: source_data/Семинар 2 Memory and Guardrails.ipynb (строки 1619-1712)

from langchain.retrievers.hyde import HypotheticalDocumentEmbedder
from langchain.chains import RetrievalQA

# HyDE генерирует гипотетический ответ, затем ищет похожие документы
hyde = HypotheticalDocumentEmbedder(
    llm_chain=llm_chain,  # LLM генерирует гипотетический ответ
    base_retriever=base_retriever,
)

# Обычный запрос:
# Query: "багаж весит 25кг что делать"
# → Прямой поиск без HyDE

# С HyDE:
# 1. LLM генерирует: "Согласно политике авиакомпании, багаж весом
#    более 23кг считается сверхустановленным лимитом и оплачивается..."
# 2. Эмбеддим гипотетический ответ
# 3. Ищем похожие реальные документы

result = hyde.invoke("багаж весит 25кг что делать")
# HyDE дает +15-20% улучшение quality retrieval
```

---

## PII (Personally Identifiable Information)

### Сниппет 6: Обнаружение PII

```python
# Источник: source_data/Семинар 2 Memory and Guardrails.ipynb (строки 1-47)

import re
from typing import Optional

class PIIDetector:
    """Детектор персональных данных."""
    
    PATTERNS = {
        "email": r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
        "phone": r"\+?[7-9]\d{9,}",  # Российские номера
        "passport": r"\d{4}\s?\d{6}",  # Российский паспорт
        "birth_date": r"\d{2}\.\d{2}\.\d{4}",
        "card": r"\d{4}\s?\d{4}\s?\d{4}\s?\d{4}",
    }

    def detect(self, text: str) -> dict[str, list[dict]]:
        results = {}
        for pii_type, pattern in self.PATTERNS.items():
            matches = re.finditer(pattern, text, re.IGNORECASE)
            results[pii_type] = [
                {"value": m.group(), "start": m.start(), "end": m.end()}
                for m in matches
            ]
        return {k: v for k, v in results.items() if v}


detector = PIIDetector()

text = "Меня зовут Иван Петров. Email: ivan@example.com, тел: +79001234567"
found = detector.detect(text)
print(found)
# {'email': [{'value': 'ivan@example.com', ...}], 
#  'phone': [{'value': '+79001234567', ...}]}
```

### Сниппет 7: Маскирование PII

```python
# Источник: source_data/Семинар 2 Memory and Guardrails.ipynb (строки 1-47)

class PIIMasker:
    """Маскирование персональных данных."""
    
    MASKED = {
        "email": "[EMAIL]",
        "phone": "[PHONE]",
        "passport": "[ПАСПОРТ]",
        "birth_date": "[ДАТА РОЖДЕНИЯ]",
        "card": "[CARD]",
    }

    def mask(self, text: str) -> tuple[str, dict]:
        detector = PIIDetector()
        found = detector.detect(text)
        
        masked_text = text
        # Маскируем в обратном порядке (чтобы не сбить индексы)
        for pii_type in reversed(list(found.keys())):
            for match in sorted(found[pii_type], key=lambda x: x["start"], reverse=True):
                masked_text = (
                    masked_text[:match["start"]] 
                    + self.MASKED[pii_type] 
                    + masked_text[match["end"]:]
                )
        
        return masked_text, found


masker = PIIMasker()
text = "ivan@example.com +79001234567"
masked, found = masker.mask(text)
print(masked)  # [EMAIL] [PHONE]
```

---

## Guardrails

### Что такое Guardrails

```
                    ┌──────────────────────────────────┐
                    │         GUARDRAILS                │
                    │      (Защитные ограждения)      │
                    └─────────────────┬──────────────────┘
                                      │
        ┌─────────────────────────────┼─────────────────────────────┐
        │                             │                             │
        ▼                             ▼                             ▼
┌─────────────┐              ┌─────────────┐              ┌─────────────┐
│ Input Guards│              │Output Guards│              │Action Guards│
│(проверка    │              │(проверка    │              │(проверка    │
│  ввода)     │              │  вывода)    │              │  действий)  │
└─────────────┘              └─────────────┘              └─────────────┘
       │                             │                             │
       ▼                             ▼                             ▼
  Фильтрация                  Форматирование            Ограничение
  нежелательных               ответов                  опасных команд
  запросов                                                │
                                                      ▼
                                          Human-in-the-Loop
```

### Сниппет 8: Валидация ввода

```python
# Источник: source_data/Семинар 2 Memory and Guardrails.ipynb (строки 1-47)

from pydantic import BaseModel, field_validator
from typing import Literal

class UserQuery(BaseModel):
    """Валидация запроса пользователя."""
    
    query: str
    intent: Literal[
        "search_flights", 
        "book_flight", 
        "cancel_booking",
        "get_booking",
        "update_booking",
        "other"
    ]
    entities: dict = {}
    
    @field_validator("query")
    @classmethod
    def validate_query(cls, v: str) -> str:
        # Проверка на токсичность
        TOXIC_PATTERNS = ["п insult", "п мат"]
        for pattern in TOXIC_PATTERNS:
            if pattern in v.lower():
                raise ValueError("Обнаружен нежелательный контент")
        
        # Минимальная длина
        if len(v.strip()) < 2:
            raise ValueError("Слишком короткий запрос")
        
        # Максимальная длина
        if len(v) > 500:
            raise ValueError("Слишком длинный запрос")
        
        return v
```

### Сниппет 9: Фильтрация вывода

```python
# Источник: source_data/Семинар 2 Memory and Guardrails.ipynb (строки 1-47)

class OutputGuard:
    """Проверка и фильтрация вывода."""
    
    def __init__(self):
        self.banned_patterns = [
            "пароль", "пароль от аккаунта", "секретный ключ",
            "токен авторизации", "api_key", "private key"
        ]
    
    def validate(self, output: str) -> tuple[bool, str]:
        output_lower = output.lower()
        
        for pattern in self.banned_patterns:
            if pattern in output_lower:
                return False, f"Обнаружен запрещенный контент: {pattern}"
        
        return True, output
    
    def format_check(self, output: str, expected_format: str) -> bool:
        """Проверка формата вывода."""
        if expected_format == "json":
            try:
                json.loads(output)
                return True
            except json.JSONDecodeError:
                return False
        
        return True


guard = OutputGuard()
is_valid, message = guard.validate("Ваш пароль: 12345")
print(is_valid, message)  # False Обнаружен запрещенный контент: пароль
```

### Сниппет 10: Guardrails с LangChain

```python
# Источник: source_data/Семинар 2 Memory and Guardrails.ipynb (строки 1-47)

from langchain.output_parsers import ResponseSchema
from langchain.output_parsers import StructuredOutputParser

# Определение схемы ответа
response_schemas = [
    ResponseSchema(
        name="answer", 
        description="Ответ пользователю (только факты из контекста)",
        type="string"
    ),
    ResponseSchema(
        name="needs_confirmation", 
        description="Требуется ли подтверждение от пользователя",
        type="boolean"
    ),
]

output_parser = StructuredOutputParser(
    response_schemas=response_schemas
)

# Формат ответа:
# {"answer": "...", "needs_confirmation": true/false}

# LLM должен следовать этой схеме
# Этоguardrail для структурированного вывода
```

---

## Human-in-the-Loop

### Сниппет 11: Подтверждение опасных действий

```python
# Источник: source_data/Семинар 2 Memory and Guardrails.ipynb (строки 1-47)

class HumanApproval:
    """Ожидание подтверждения от человека для опасных операций."""
    
    HIGH_RISK_ACTIONS = {
        "cancel_booking",    # Отмена бронирования
        "refund",           # Возврат денег
        "delete_passenger", # Удаление пассажира
        "change_email",    # Смена email
    }
    
    def should_ask_approval(self, action: str) -> bool:
        return action in self.HIGH_RISK_ACTIONS
    
    def format_approval_request(self, action: str, details: dict) -> str:
        messages = {
            "cancel_booking": (
                f"Подтвердите отмену бронирования {details.get('booking_id')}. "
                f"Возможен штраф: {details.get('fee', 'уточняется'}"
            ),
            "refund": (
                f"Подтвердите возврат средств за бронь {details.get('booking_id')}. "
                f"Сумма: {details.get('amount', 'уточняется')}"
            ),
        }
        return messages.get(action, f"Подтвердите действие: {action}")


approval = HumanApproval()

if approval.should_ask_approval("cancel_booking"):
    request = approval.format_approval_request(
        "cancel_booking", 
        {"booking_id": "BK-789", "fee": "5000 руб"}
    )
    # await user_confirmation(request)
```

### Сниппет 12: Escalation workflow

```python
# Источник: source_data/Семинар 2 Memory and Guardrails.ipynb (строки 1-47)

class EscalationManager:
    """Эскалация на оператора для сл��жн��х случаев."""
    
    ESCALATION_TRIGGERS = [
        "legal",           # Юридические вопросы
        "compensation",  # Компенсации > 10000
        "complaint",      # Жалобы
        "refund_dispute", # Споры по возврату
    ]
    
    def should_escalate(self, query: str, context: dict = None) -> bool:
        query_lower = query.lower()
        
        for trigger in self.ESCALATION_TRIGGERS:
            if trigger in query_lower:
                return True
        
        # Проверка суммы компенсации
        if context and context.get("amount", 0) > 10000:
            return True
        
        return False
    
    def format_escalation(self, query: str, context: dict) -> str:
        summary = context.get("summary", "Нет сводки")
        history = context.get("history", [])[-3:]  # Последние 3 сообщения
        
        return f"""Передано оператору:
        
Вопрос: {query}
Сводка: {summary}
История: {history}
"""


escalation = EscalationManager()

if escalation.should_escalate("Хочу подать жалобу на задержку рейса"):
    msg = escalation.format_escalation(
        "Хочу подать жалобу", 
        {"summary": "Задержка рейса 4 часа", "history": [...]}
    )
    # send_to_operator(msg)
```

---

## Практический пример: Agent с памятью и guardrails

```python
# Источник: source_data/Семинар 2 Memory and Guardrails.ipynb (строки 1-47)

from langgraph.graph import StateGraph
from typing import TypedDict

class AgentState(TypedDict):
    """Состояние агента с памятью."""
    messages: list  # История разговора
    context: dict   # Векторный контекст (RAG)
    user_data: dict # Данные пользователя из БД
    intent: str     # Определенный интент
    approved: bool  # Флаг подтверждения


def create_airline_agent() -> StateGraph:
    """Создание airline агента с памятью и guardrails."""
    
    graph = StateGraph(AgentState)
    
    # Узлы графа
    graph.add_node("classify", classify_intent)      # Определение интента
    graph.add_node("retrieve", retrieve_context)    # RAG поиск
    graph.add_node("guardrails", validate_action)       # Проверка guardrails
    graph.add_node("execute", execute_tool)        # Выполнение инструмента
    graph.add_node("respond", format_response)  # Форматирование ответа
    
    # Ребра графа
    graph.add_edge("__start__", "classify")
    graph.add_edge("classify", "retrieve")
    graph.add_edge("retrieve", "guardrails")
    
    # Условные переходы
    graph.add_conditional_edges(
        "guardrails",
        should_escalate_or_approve,
        {
            "approve": "execute",
            "human_approval": "request_approval",
            "escalate": "escalate_to_operator",
        }
    )
    
    graph.add_edge("execute", "respond")
    graph.add_edge("respond", "__end__")
    
    return graph.compile()


# Пример использования
agent = create_airline_agent()

result = agent.invoke({
    "messages": [HumanMessage(content="Отменить бронь BK-789")],
    "context": {},
    "user_data": {"user_id": "U123"},
})
# Агент автоматически:
# 1. Определяет интент cancel_booking
# 2. Ищет документы по политике отмены
# 3. Проверяет guardrails (требует подтверждения)
# 4. Запрашивает подтверждение у пользователя
# 5. Выполняет отмену после подтверждения
```

---

## Диаграмма: Полная архитектура

```
┌────────────────────────────────────────────────────────────────────┐
│                    AIRLINE AGENT ARCHITECTURE                        │
└────────────────────────────────────────────────────────────────────┘

                         ┌─────────────────────────────────────┐
                         │           USER INPUT                │
                         └──────────────────┬──────────────────────┘
                                            │
                                            ▼
                         ┌─────────────────────────────────────┐
                         │         INPUT GUARDRAILS            │
                         │   (валидация, PII, токсичность)     │
                         └──────────────────┬──────────────────────┘
                                            │
                                            ▼
                         ┌─────────────────────────────────────┐
                         │              RETRIEVAL              │
                         │   (RAG + HyDE по базе знаний)       │
                         └──────────────────┬──────────────────────┘
                                            │
                                            ▼
                         ┌─────────────────────────────────────┐
                         │          CLASSIFY INTENT            │
                         │  (search_flights, book_flight...)  │
                         └──────────────────┬──────────────────────┘
                                            │
                         ┌──────────────────┼──────────────────┐
                         ▼                                      ▼
              ┌─────────────────────┐               ┌─────────────────────┐
              │    LOW RISK         │               │    HIGH RISK        │
              │  (search, info)     │               │  (cancel, refund)    │
              └─────────┬───────────┘               └──────────┬────────┘
                        │                                      │
                        ▼                                      ▼
              ┌─────────────────────┐               ┌─────────────────────���
              │    EXECUTE TOOL      │               │  HUMAN APPROVAL    │
              └─────────┬───────────┘               └──────────┬────────┘
                        │                                      │
                        ▼                                      ▼
              ┌─────────────────────┐               ┌─────────────────────┐
              │  OUTPUT GUARDRAILS   │               │   ESCALATION        │
              │  (PII, формат)       │               │   (operator)        │
              └─────────┬───────────┘               └─────────────────────┘
                        │
                        ▼
              ┌─────────────────────┐
              │     RESPONSE         │
              └─────────────────────┘
```

---

## Источники данных

| Файл | Строки | Содержание |
|------|--------|-------------|
| `Семинар 2 Memory and Guardrails.ipynb` | 1-47 | ConversationBufferMemory |
| `Семинар 2 Memory and Guardrails.ipynb` | 1-47 | Summary Memory |
| `Семинар 2 Memory and Guardrails.ipynb` | 1619-1712 | RAG, HyDE |
| `Семинар 2 Memory and Guardrails.ipynb` | 1-47 | PII detection/masking |
| `Семинар 2 Memory and Guardrails.ipynb` | 1-47 | Input/Output Guards |
| `Семинар 2 Memory and Guardrails.ipynb` | 1-47 | Human-in-the-loop |

---

## Следующий шаг

→ [Многоагентные системы](04-multi-agent-systems.md)

## Дополнительные ресурсы

- LangChain Memory: https://python.langchain.com/docs/modules/memory
- RAG techniques: https://python.langchain.com/docs/modules/data_connection
- Guardrails: https://docs.guardrailsai.com