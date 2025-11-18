import os
from langchain_community.embeddings import OllamaEmbeddings

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
llm = OllamaEmbeddings(model='llama2')

text = input("Enter a text: ")
response = llm.embed_query(text)
print(response)