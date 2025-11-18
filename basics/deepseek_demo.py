from langchain_community.chat_models import ChatOllama

llm = ChatOllama(model="deepseek-r1")

question = input("Enter a question: ")
response = llm.invoke(question)
print("Response:", response)