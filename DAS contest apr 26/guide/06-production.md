# 6. Production Engineering

## Введение

Production Engineering охватывает observability, retry логику, безопасность и масштабирование агентов в продакшене.

## Production компоненты

```

       │                      │                      │
       ▼                      ▼                      ▼
┌─────────────┐      ┌─────────────┐      ┌─────────────┐
│Observability│      │   Retry    │      │  Security  │
│(наблюдаемость)│    │ (повторные │      │(безопасность)│
│             │      │   попытки)  │      │             │
│- Tracing   │      │- Exponential│      │- Auth     │
│- Metrics  │      │  backoff   │      │- Rate limit│
│- Logging  │      │- Circuit   │      │- PII mask │
│           │      │  breaker   │      │- Input    │
└─────────────┘      └─────────────┘      └─────────────┘
```

---

## Observability

### Сниппет 1: Langfuse integration

```python
# Источник: source_data/Лекция 5.1 + 5.2 Production Engineering for LLM Agents.pdf

from langfuse import Langfuse
from langfuse.decorators import observe

langfuse = Langfuse(
    secret_key="{{LANGFUSE_SECRET_KEY}}",
    public_key="pk-...",
    host="https://cloud.langfuse.com"
)

@observe()
def airline_agent(query: str, user_id: str) -> dict:
    with langfuse.start_span("airline-agent") as span:
        span.update(
            input=query,
            metadata={"user_id": user_id, "version": "v1.0"}
        )
        result = agent.invoke(query)
        span.update(output=result)
        return result
```

---

## Retry логика

### Сниппет 2: Exponential backoff

```python
# Источник: source_data/Лекция 5.1 + 5.2 Production Engineering for LLM Agents.pdf

import time
from functools import wraps

def retry_with_backoff(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if attempt == max_retries:
                        raise
                    delay = min(base_delay * (2 ** attempt), max_delay)
                    time.sleep(delay)
        return wrapper
    return decorator


@retry_with_backoff(max_retries=3)
def call_llm(prompt: str) -> str:
    return llm.invoke(prompt)
```

### Сниппет 3: Circuit breaker

```python
# Источник: source_data/Лекция 5.1 + 5.2 Production Engineering for LLM Agents.pdf

class CircuitBreaker:
    def __init__(self, failure_threshold: int = 5, recovery_timeout: float = 60.0):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.failure_count = 0
        self.last_failure_time = None
        self.state = "closed"
    
    def call(self, func, *args, **kwargs):
        if self.state == "open" and time.time() - self.last_failure_time > self.recovery_timeout:
            self.state = "half_open"
        elif self.state == "open":
            raise Exception("Circuit is OPEN")
        
        try:
            result = func(*args, **kwargs)
            self.failure_count = max(0, self.failure_count - 1)
            return result
        except Exception as e:
            self.failure_count += 1
            self.last_failure_time = time.time()
            if self.failure_count >= self.failure_threshold:
                self.state = "open"
            raise
```

---

## Безопасность

### Сниппет 4: Rate limiting

```python
# Источник: source_data/Лекция 5.1 + 5.2 Production Engineering for LLM Agents.pdf

from datetime import datetime, timedelta

class RateLimiter:
    def __init__(self, requests_per_minute: int = 60, requests_per_hour: int = 1000):
        self.requests_per_minute = requests_per_minute
        self.requests_per_hour = requests_per_hour
        self.minute_buckets = {}
        self.hour_buckets = {}
    
    def check(self, user_id: str) -> tuple[bool, str]:
        now = datetime.now()
        minute_ago = now - timedelta(minutes=1)
        
        bucket = self.minute_buckets.get(user_id, [])
        bucket = [t for t in bucket if t > minute_ago]
        
        if len(bucket) >= self.requests_per_minute:
            return False, "Rate limit exceeded"
        
        bucket.append(now)
        self.minute_buckets[user_id] = bucket
        return True, "OK"


rate_limiter = RateLimiter()
```

---

## Источники данных

| Файл | Строки | Содержание |
|------|--------|-------------|
| `Лекция 5.1 + 5.2 Production Engineering...pdf` | - | Observability, retry, security |