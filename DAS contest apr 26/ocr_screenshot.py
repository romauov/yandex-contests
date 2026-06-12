import os
import base64
from pathlib import Path
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

FOLDER_ID = "{{YANDEX_FOLDER_ID}}"
YA_KEY = "{{YANDEX_API_KEY}}"
MODEL_ID = f"gpt://{FOLDER_ID}/gemma-3-27b-it/latest"

llm = ChatOpenAI(
    model=MODEL_ID,
    api_key=YA_KEY,
    base_url="https://llm.api.cloud.yandex.net/v1",
)

SYSTEM_PROMPT = """Ты — OCR система для извлечения вопросов и вариантов ответов из скриншотов тестов/викторин.

Извлеки из изображения:
1. Вопрос (полный текст вопроса)
2. Варианты ответов (A, B, C, D и т.д.) — ВСЕ варианты
3. Правильный ответ (отмечен галочкой/чекбоксом) — ЕСЛИ видно

Формат вывода строго:
# Вопрос
<текст вопроса>

# Варианты ответов
A. <текст варианта A>
B. <текст варианта B>
C. <текст варианта C>
D. <текст варианта D>
...

# Правильный ответ
<буква правильного варианта или "неизвестно">

Важно:
- Сохраняй ВСЕ варианты ответов
- Если вариант ответа обрезан — напиши "..."
- Если не можешь распознать элемент — напиши "не распознано"
- Правильный ответ указывай ТОЛЬКО если он явно отмечен (галочка, жирный шрифт и т.д.)"""


def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def extract_question_from_image(image_path: str) -> str:
    img_b64 = encode_image(image_path)

    message = HumanMessage(content=[
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
        {"type": "text", "text": "Извлеки вопрос и варианты ответов из этого скриншота."}
    ])

    response = llm.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        message
    ])

    return response.content


def process_screenshot(image_path: str, output_dir: str = "questions") -> Path:
    os.makedirs(output_dir, exist_ok=True)

    filename = Path(image_path).stem
    output_path = Path(output_dir) / f"{filename}.md"

    print(f"Processing: {image_path}")
    result = extract_question_from_image(image_path)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"# Скриншот: {Path(image_path).name}\n\n")
        f.write("---\n\n")
        f.write(result)
        f.write("\n\n---\n\n")
        f.write("# Правильный ответ\n\n")
        f.write("Пока не заполнено\n")

    print(f"Saved to: {output_path}")
    return output_path


def main():
    screenshots_dir = Path("screenshots")
    if not screenshots_dir.exists():
        print("No screenshots folder found")
        return

    image_files = (
        list(screenshots_dir.glob("*.png")) +
        list(screenshots_dir.glob("*.jpg")) +
        list(screenshots_dir.glob("*.jpeg"))
    )

    if not image_files:
        print("No images found in screenshots folder")
        return

    print(f"Found {len(image_files)} image(s)")

    for image_path in image_files:
        try:
            process_screenshot(str(image_path))
        except Exception as e:
            print(f"Error processing {image_path}: {e}")


if __name__ == "__main__":
    main()