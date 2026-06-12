# AI Shopping Agent — Архитектура и описание

## Обзор

Решение реализует три уровня AI Agent систем в рамках единого проекта:
1. **Task 1** — Tool-Calling Agent (ReAct loop)
2. **Task 2** — Memory Agent (long-term + short-term memory)
3. **Task 3** — Multi-Agent System (MAS)

---

## Task 1: Tool-Calling Agent (ReAct Loop)

### Архитектура

```
┌─────────────────────────────────────────────────────────────┐
│                      ReAct Loop                              │
│                                                             │
│  ┌─────────┐    LLM     ┌─────────┐    Tool     ┌─────────┐ │
│  │  User   │ ────────► │   LLM   │ ─────────► │  Tools  │ │
│  │ Message │            │ + Tools │            │ Results │ │
│  └─────────┘            └────┬────┘            └────▲────┘ │
│                              │                       │      │
│                              │    ToolMessage        │      │
│                              └───────────────────────┘      │
└─────────────────────────────────────────────────────────────┘
```

### Компоненты

#### 1. Tool Schema
```python
SHOP_TOOLS_SCHEMA = [
    convert_to_openai_tool(search_products),
    convert_to_openai_tool(add_to_cart),
]
```
- `search_products` — поиск по каталогу с фильтрами (query, category, brand, max_price, sort_by)
- `add_to_cart` — добавление товара в корзину

#### 2. ReAct Agent
```python
def run_shopping_agent(user_message, state, tools, tracer):
    messages = [HumanMessage(content=user_message)]
    while True:
        response = llm_chat(messages, tools=SHOP_TOOLS_SCHEMA)
        messages.append(response)
        if not response.tool_calls:
            return response.content
        for call in response.tool_calls:
            # Execute tool, record in tracer, add ToolMessage to history
```

### Принцип работы

1. **Thought**: LLM анализирует запрос, решает нужен ли tool call
2. **Action**: LLM вызывает `search_products` или `add_to_cart`
3. **Observation**: Результат возвращается как `ToolMessage`, добавляется в историю
4. **Loop**: Повторяется до тех пор, пока LLM не ответит текстом (без tool_calls)

### Паттерны из metagent

- **W3**: ReAct когда tools важны — наблюдение после каждого action
- **W4**: Разделение генерации и выполнения — runtime выполняет, не модель
- **F4**: Разделение выбора и выполнения tool

---

## Task 2: Memory Agent

### Архитектура памяти

```
┌─────────────────────────────────────────────────────────────┐
│                    Memory Architecture                       │
│                                                             │
│  ┌──────────────────┐         ┌──────────────────┐         │
│  │  Long-Term       │         │  Short-Term      │         │
│  │  Memory          │         │  Memory          │         │
│  │                  │         │                  │         │
│  │  user_profile.json│         │  history[]       │         │
│  │  (persistent)     │         │  (session)       │         │
│  └────────┬─────────┘         └────────┬─────────┘         │
│           │                            │                   │
│           │ load/save                  │ extend           │
│           ▼                            ▼                   │
│  ┌─────────────────────────────────────────────┐           │
│  │              Agent Context                    │           │
│  │  SystemMessage + history + profile info      │           │
│  └─────────────────────────────────────────────┘           │
└─────────────────────────────────────────────────────────────┘
```

### Компоненты

#### 1. Long-Term Memory
```python
PROFILE_PATH = Path("user_profile.json")

def load_profile(path):
    if path.exists():
        return json.load(open(path))
    return {}

def save_profile(profile, path):
    json.dump(profile, open(path, "w"), indent=2)
```

#### 2. Short-Term Memory
```python
history = []  # Список всех сообщений (HumanMessage, AIMessage, ToolMessage)
```

#### 3. Update Profile Tool
```python
def update_profile(key, value, path):
    profile = load_profile(path)
    profile[key] = value
    save_profile(profile, path)
    return {"ok": True, "profile": profile}
```

#### 4. Memory Agent с SystemMessage
```python
def run_memory_agent(user_message, state, tools, tracer, history, profile_path):
    profile = load_profile(profile_path)
    info = "Profile: " + json.dumps(profile) if profile else "No profile"
    messages.append(SystemMessage(content="You are a shopping assistant. IMPORTANT: When user mentions preferences, you MUST call update_profile tool..." + info))
    messages.extend(history)  # Short-term memory
    messages.append(HumanMessage(content=user_message))
    # ReAct loop...
```

### Принцип работы

1. **Load profile**: При старте загружается профиль из файла
2. **Inject context**: Профиль передаётся через SystemMessage
3. **Track history**: Все сообщения сохраняются в history
4. **Save preferences**: Когда пользователь упоминает предпочтение — вызывается `update_profile`
5. **Persist**: Профиль записывается в файл для следующих сессий

### Паттерны из metagent

- **M1-M3**: Разделение short-term и long-term memory
- **M5**: Нормализация входных данных перед использованием
- **M12**: Memory retrieval только где нужно

---

## Task 3: Multi-Agent System

### Архитектура

```
┌─────────────────────────────────────────────────────────────────┐
│                   CoordinatorAgent                               │
│  "Find the best wireless mouse under 120 dollars and add to cart"│
└─────────────────────────────────────────────────────────────────┘
                    │
        ┌───────────┼───────────┬───────────┐
        ▼           ▼           ▼           ▼
   ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐
   │Retriever│ │  Pros   │ │  Cons   │ │ Ranker  │
   │  Agent  │ │  Agent  │ │  Agent  │ │  Agent  │
   └────┬────┘ └────┬────┘ └────┬────┘ └────┬────┘
        │           │           │           │
        ▼           │           │           │
   ctx.candidates  │           │           │
   ctx.max_price   │           │           │
        └──────────┴───────────┴───────────┘
                              │
                              ▼
                    ┌─────────────────┐
                    │  Shared Context │
                    │                 │
                    │ ctx.pros[id]     │
                    │ ctx.cons[id]     │
                    │ ctx.best        │
                    └─────────────────┘
```

### Компоненты

#### 1. RetrieverAgent (LLM + Tools)
```python
class RetrieverAgent:
    VALID_CATEGORIES = {"headphones", "earbuds", "mouse", "keyboard", "ereader"}
    def run(self, ctx, state, tools, tracer):
        msgs = [SystemMessage(content="Search products."), HumanMessage(content=ctx.query)]
        resp = llm_chat(msgs, tools=[convert_to_openai_tool(search_products)])
        if resp.tool_calls:
            for c in resp.tool_calls:
                cargs = {k: v for k, v in cargs.items() if k in VALID_KEYS}
                if invalid_category: del cargs["category"]
                r = tools.search_products(**cargs)
                ctx.candidates = r[:5]
        # Extract max_price from query
        m = re.search(r"under\s*(\d+)\s*dollars", ctx.query.lower())
        if m: ctx.max_price = float(m.group(1))
        return ctx
```

**Особенности:**
- Валидация параметров (защита от hallucination в category)
- Ограничение результатов до 5 кандидатов
- Извлечение max_price из текста запроса

#### 2. ProsAgent (LLM only)
```python
class ProsAgent:
    def run(self, ctx, tracer):
        for c in ctx.candidates:
            ctx.pros[c["id"]] = ""  # Initialize
        desc = "\n".join([p["id"] + ": " + p["name"] + " ($" + p["price"] + ")" for p in ctx.candidates])
        msgs = [SystemMessage(content="List pros for each product ID. Format: product_id: pros text"), HumanMessage(content=desc)]
        resp = llm_chat(msgs)
        # Parse response into ctx.pros dict
        return ctx
```

**Особенности:**
- Предварительная инициализация `ctx.pros` — гарантирует заполнение
- Парсинг LLM ответа по формату `product_id: pros`

#### 3. ConsAgent (LLM only)
```python
class ConsAgent:
    def run(self, ctx, tracer):
        # Analogous to ProsAgent
        return ctx
```

#### 4. RankerAgent (Logic only)
```python
class RankerAgent:
    def run(self, ctx, tracer):
        cand = ctx.candidates[:]
        if ctx.max_price:
            cand = [c for c in cand if c["price"] <= ctx.max_price]
        if cand:
            cand.sort(key=lambda x: (-x["rating"], x["price"]))  # Rating desc, price asc
            ctx.best = cand[0]
        return ctx
```

**Особенности:**
- Фильтрация по max_price
- Сортировка: сначала highest rating, затем lowest price (tie-break)

#### 5. CoordinatorAgent (Orchestrator)
```python
class CoordinatorAgent:
    def run(self, msg, state, tools):
        trace = []; ctx = AgentContext(query=msg)
        ctx = self.r.run(ctx, state, tools, ToolTracer()); trace.append("delegate_retriever")
        ctx = self.p.run(ctx, ToolTracer()); trace.append("delegate_pros")
        ctx = self.c.run(ctx, ToolTracer()); trace.append("delegate_cons")
        ctx = self.rk.run(ctx, ToolTracer()); trace.append("delegate_ranker")
        if ctx.best and "add" in msg.lower() and "cart" in msg.lower():
            tools.add_to_cart(state, ctx.best["id"]); trace.append("delegate_cart")
        return AgentResult(response=resp, trace=trace, context=ctx)
```

### Flow диаграмма

```
User Query
    │
    ▼
┌───────────────────┐
│ CoordinatorAgent  │
└─────────┬─────────┘
          │
    ┌─────┴─────┐
    ▼           │
┌───────────┐   │
│ Retriever │───┘
│   Agent   │   (search → ctx.candidates)
└─────┬─────┘
      │
      ▼
┌───────────┐
│  Pros     │  (LLM → ctx.pros)
│  Agent    │
└─────┬─────┘
      │
      ▼
┌───────────┐
│  Cons     │  (LLM → ctx.cons)
│  Agent    │
└─────┬─────┘
      │
      ▼
┌───────────┐
│  Ranker   │  (Logic → ctx.best)
│  Agent    │
└─────┬─────┘
      │
      ▼
┌───────────────────┐
│ Add to cart?      │
│ (if "add" in msg) │
└───────────────────┘
```

### Паттерны из metagent

- **W7-W8**: MAS когда декомпозиция упрощает prompts
- **W9**: Каждый специалист имеет узкий toolset
- **W10**: Handoff между агентами через shared context
- **W12**: Tracing полного workflow
- **B4**: TAO loop явный в каждом агенте
- **B8**: RetrieverAgent получает только search_products

---

## Сводная таблица архитектуры

| Компонент | Runtime | Tools | Memory | Output |
|-----------|---------|-------|--------|--------|
| **Task 1** | ReAct loop | search, add | none | text response |
| **Task 2** | ReAct loop + Memory | search, add, update_profile | profile.json + history | text response |
| **Task 3** | Coordinator | Retriever→search only | ctx object | AgentResult |

---

## Ключевые решения

### 1. Tool Schema через docstrings
```python
def search_products(...):
    """Search for products in catalog."""
    return TOOLS.search_products(...)
```
Описание генерируется из docstring через `convert_to_openai_tool`.

### 2. Robust parsing в ProsAgent/ConsAgent
```python
for c in ctx.candidates:
    ctx.pros[c["id"]] = ""  # Pre-init
# ... LLM call ...
for line in resp.content.strip().split("\n"):
    if ":" in line:
        parts = line.split(":", 1)
        if len(parts) == 2 and parts[0].strip() in ctx.pros:
            ctx.pros[parts[0].strip()] = parts[1].strip()
```
Предварительная инициализация гарантирует заполнение даже при partial parse.

### 3. Category validation в RetrieverAgent
```python
VALID_CATEGORIES = {"headphones", "earbuds", "mouse", "keyboard", "ereader"}
if cargs.get("category") and cargs["category"].lower() not in self.VALID_CATEGORIES:
    del cargs["category"]
```
Защита от hallucination — LLM может добавить несуществующую категорию.

### 4. Shared context object
```python
@dataclass
class AgentContext:
    query: str
    max_price: float | None
    candidates: list[dict]
    pros: dict[str, str]
    cons: dict[str, str]
    best: dict | None
```
Все агенты в Task 3 работают с одним объектом `ctx`.

---

## Тесты

| Тест | Описание | Статус |
|------|----------|--------|
| 1.A | Search wireless headphones under $150 | ✓ |
| 1.B | Search + add cheapest mouse | ✓ |
| 1.C | Best keyboard, add to cart | ✓ |
| 2.A | Save user preferences | ✓ |
| 2.B | Load profile in new session | ✓ |
| 2.C | Short-term memory across turns | ✓ |
| 3.A | Full cycle: search→pros→cons→rank→cart | ✓ |
| 3.B | Search without add to cart | ✓ |
| 3.C | Ranker tie-break (equal rating) | ✓ |
| 3.D | Ranker respects max_price | ✓ |

---

## Заключение

Решение демонстрирует три уровня AI Agent систем:
- **Tool-Calling Agent**: базовый ReAct loop
- **Memory Agent**: добавление persistence и session history
- **Multi-Agent System**: координация специализированных агентов через shared context

Архитектура следует принципам из metagent:
- Простая структура где возможно
- Явные contracts между компонентами
- Hard stops (max iterations)
- Трассировка действий