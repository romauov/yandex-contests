import json
import re
import pickle

import nltk
from transformers import AutoProcessor, AutoModelForCausalLM


MODEL_DIR = "./weights"
MAX_NEW_TOKENS = 1024
CHUNK_SENTENCES = 5

SYSTEM_PROMPT = """Ты профессиональный переводчик с английского на русский язык.

Правила перевода:
1. Передай смысл и стиль оригинала (формальный/неформальный)
2. Переводи термины и имена собственные единообразно во всём тексте
3. Не добавляй пояснений, комментариев, мета-текста вроде "Вот перевод:" — только перевод
4. Сохраняй абзацную структуру оригинала
5. Используй естественный русский язык, избегай калькирования
6. Если есть контекст из предыдущей части — учитывай его для согласованности

Текст для перевода:"""

CONTEXT_PROMPT = """Ты профессиональный переводчик с английского на русский язык.

Ниже дана предыдущая часть текста и её перевод (для контекста).
Продолжи перевод следующего фрагмента, сохраняя терминологию и стиль.

Предыдущий перевод:
{prev_translation}

Фрагмент для перевода:"""


def split_into_sentences(text: str) -> list[str]:
    sentences = nltk.sent_tokenize(text, language="english")
    return [s.strip() for s in sentences if s.strip()]


def clean_translation(text: str) -> str:
    text = re.sub(
        r'^(Вот перевод:|Перевод:|Translation:|Перевод текста:)\s*',
        '',
        text,
        flags=re.IGNORECASE
    ).strip()
    text = re.sub(
        r'^["\']|["\']$',
        '',
        text.strip()
    ).strip()
    return text


MAX_CHUNK_CHARS = 800


def translate_chunk(
    model,
    processor,
    chunk_text: str,
    prev_translation: str | None = None,
) -> str:
    if prev_translation:
        prompt = CONTEXT_PROMPT.format(prev_translation=prev_translation)
    else:
        prompt = SYSTEM_PROMPT

    full_prompt = prompt + "\n\n" + chunk_text

    text = processor.apply_chat_template(
        [{"role": "user", "content": full_prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    inputs = processor(text=text, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[-1]

    outputs = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS)
    response = processor.decode(outputs[0][input_len:], skip_special_tokens=False)

    result = processor.parse_response(response)["content"]

    del inputs, outputs
    return result


def _build_chunks(sentences: list[str]) -> list[list[str]]:
    chunks = []
    current = []
    current_len = 0
    for s in sentences:
        if len(current) >= CHUNK_SENTENCES or (current and current_len + len(s) > MAX_CHUNK_CHARS):
            chunks.append(current)
            current = []
            current_len = 0
        current.append(s)
        current_len += len(s)
    if current:
        chunks.append(current)
    return chunks


def translate_paragraph(
    model,
    processor,
    src_text: str,
) -> str:
    sentences = split_into_sentences(src_text)

    if len(sentences) <= CHUNK_SENTENCES:
        translation = translate_chunk(model, processor, src_text, prev_translation=None)
        return clean_translation(translation)

    chunks = _build_chunks(sentences)
    translations = []

    for chunk in chunks:
        chunk_text = " ".join(chunk)
        prev = translations[-1] if translations else None
        translation = translate_chunk(model, processor, chunk_text, prev_translation=prev)
        translation = clean_translation(translation)
        translations.append(translation)

    return " ".join(translations)


def main() -> None:
    nltk.data.path.insert(0, "./nltk_data")

    with open("input.pickle", "rb") as f:
        rows = pickle.load(f)

    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        dtype="auto",
        device_map="auto",
    )

    results = []
    for row in rows:
        translation = translate_paragraph(model, processor, row["src"])
        results.append({
            "rid": row["rid"],
            "translation": translation,
        })

    with open("output.json", "w") as f:
        json.dump(results, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
