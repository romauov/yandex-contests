import csv
import json
import pickle
import random

from transformers import AutoProcessor, AutoModelForCausalLM


MODEL_DIR = "./weights"
MAX_NEW_TOKENS = 128
PARALLEL_CORPUS = "ab-ru-parallel.csv"
NUM_SHOTS = 5

SYSTEM_PROMPT = """Ты профессиональный переводчик с русского на абхазский язык.

Примеры перевода:
{examples}

ВАЖНО: в ответе должен быть ТОЛЬКО перевод на абхазский язык, без пояснений и комментариев.

Текст для перевода:"""


def load_examples(path: str, n: int) -> str:
    pairs = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) >= 2:
                ru, ab = row[0].strip(), row[1].strip()
                if ru and ab:
                    pairs.append((ru, ab))
    selected = random.Random(42).sample(pairs, min(n, len(pairs)))
    return "\n".join(f"Русский: {ru}\nАбхазский: {ab}" for ru, ab in selected)


def main() -> None:
    with open("input.pickle", "rb") as f:
        rows = pickle.load(f)

    examples = load_examples(PARALLEL_CORPUS, NUM_SHOTS)
    prompt_template = SYSTEM_PROMPT.format(examples=examples)

    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype="auto", device_map="auto")

    results = []
    for row in rows:
        text = processor.apply_chat_template(
            [{"role": "user", "content": prompt_template + "\n" + row["src"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = processor(text=text, return_tensors="pt").to(model.device)
        input_len = inputs["input_ids"].shape[-1]
        outputs = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS)
        response = processor.decode(outputs[0][input_len:], skip_special_tokens=False)
        results.append({
            "rid": row["rid"],
            "translation": processor.parse_response(response)["content"],
        })
        inputs.to("cpu")

    with open("output.json", "w") as f:
        json.dump(results, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
