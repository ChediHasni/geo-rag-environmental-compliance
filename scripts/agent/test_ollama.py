from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="llama3.1:8b",
    temperature=0
)

response = llm.invoke("Explain what a protected area is in Tunisia.")

print(response.content)