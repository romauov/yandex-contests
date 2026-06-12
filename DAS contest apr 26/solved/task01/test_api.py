#!/usr/bin/env python3
"""Test with LangChain using correct model format"""

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

FOLDER_ID = "{{YANDEX_FOLDER_ID}}"
BASE_URL = "https://ai.api.cloud.yandex.net/v1"
YA_KEY = "{{YANDEX_API_KEY}}"

# Using FOLDER_ID in model name (this works with direct OpenAI client)
MODEL_ID = f"gpt://{FOLDER_ID}/gpt-oss-20b"

print("=== LangChain Test 1: with model ID as model name ===")
try:
    llm = ChatOpenAI(
        model=MODEL_ID,  # Use full model ID
        temperature=0,
        api_key=YA_KEY,
        base_url=BASE_URL,
    )
    response = llm.invoke([HumanMessage(content="Привет")])
    print(f"OK: {response.content}")
except Exception as e:
    print(f"Error: {e}")

print("\n=== LangChain Test 2: with just name, no extra ===")
try:
    llm2 = ChatOpenAI(
        model="gpt-oss-20b",
        temperature=0,
        api_key=YA_KEY,
        base_url=BASE_URL,
    )
    response = llm2.invoke([HumanMessage(content="Привет")])
    print(f"OK: {response.content}")
except Exception as e:
    print(f"Error: {e}")

print("\n=== LangChain Test 3: Check what model name looks like in request ===")
from langchain_openai.chat_models.base import BaseChatOpenAI
print(f"BaseChatOpenAI has model_kwargs: {hasattr(BaseChatOpenAI, 'model_kwargs')}")