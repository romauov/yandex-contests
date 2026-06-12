# Скриншот: F.png

---

# Вопрос
A developer accidentally removes the special tokens that mark the start and end of tool calls from the tool-description-prompt section, but keeps the tool description and the tool result text in the prompt. What is the most likely consequence?

# Варианты ответов
A. The LLM will still reliably call the tool because the tool description and tool result text are present in the prompt.
B. The LLM may start treating tool outputs as normal conversation text and become less reliable at deciding when to call tools.
C. The model will fail to run because tool calling requires these tokens at the tokenizer level.
D. The runtime will automatically reconstruct the missing special tokens.

# Правильный ответ
B

---

# Правильный ответ

Пока не заполнено
