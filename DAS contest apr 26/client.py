from dotenv import load_dotenv
load_dotenv()

import os
from openai import OpenAI
from langchain_openai import ChatOpenAI

YA_KEY = os.getenv('YA_KEY')
PROJECT = os.getenv('PROJECT')
BASE_URL = os.getenv('BASE_URL')

MODEL_ID = f"gpt://{PROJECT}/gpt-oss-20b/latest"
MODEL_NAME = "gpt-oss-20b"

client = OpenAI(
    api_key=YA_KEY,
    project=PROJECT,
    base_url=BASE_URL
)

llm = ChatOpenAI(
    model=MODEL_NAME,
    api_key=YA_KEY,
    base_url=BASE_URL,
    model_kwargs={"project": PROJECT}
)

def get_response(prompt: str, max_tokens: int = 100) -> str:
    response = client.chat.completions.create(
        model=MODEL_ID,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens
    )
    return response.choices[0].message.content

if __name__ == "__main__":
    print(get_response("Привет"))