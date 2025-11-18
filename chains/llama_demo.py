import os
from langchain_community.chat_models import ChatOllama

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
print(OPENAI_API_KEY)
llm = ChatOllama(model="llama2")

question = input("Enter a question: ")
response = llm.invoke(question)
print("Response:", response.content)