import os
from dotenv import load_dotenv

from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

load_dotenv()


def get_llm(provider="ollama"):
    """
    Returns the selected LLM.

    provider:
        - "ollama"
        - "openrouter"
    """

    if provider == "ollama":
        return ChatOllama(
            model="llama3.1:8b",   # change if you use another model
            temperature=0
        )

    elif provider == "openrouter":
        return ChatOpenAI(
            model="meta-llama/llama-4-scout-17b-16e-instruct",
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENROUTER_API_KEY"),
            temperature=0
        )

    else:
        raise ValueError("Unknown provider")