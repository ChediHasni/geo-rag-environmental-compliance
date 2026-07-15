from llm import get_llm

llm = get_llm("openrouter")

response = llm.invoke("Explain what RAG is in AI in simple terms.")

print(response.content)