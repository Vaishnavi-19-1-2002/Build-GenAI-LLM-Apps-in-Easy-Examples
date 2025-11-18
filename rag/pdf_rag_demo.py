import os

from langchain.chains.retrieval import create_retrieval_chain
from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains.combine_documents import create_stuff_documents_chain

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
embeddings = OllamaEmbeddings(model='llama2')
llm = ChatOllama(model='llama2')

documents = PyPDFLoader('academic_research_data.pdf').load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = text_splitter.split_documents(documents)
vector_store = Chroma.from_documents(chunks, embeddings)
retriever = vector_store.as_retriever()

prompt_template = ChatPromptTemplate.from_messages(
    [
        ('system', """You are an assistant for answering questions.
            Use provided content to respond. If answer isn't clear,
            acknowledge that you don't know.
            Limit your response to three concise sentences.
            {context}
        """),
        ('human', '{input}')
    ]
)

qa_chain = create_stuff_documents_chain(llm, prompt_template)
rag_chain = create_retrieval_chain(retriever, qa_chain)

print("Chat with Document")
question = input('Your question: ')

if question:
    response = rag_chain.invoke({'input': question})
    print(response['answer'])
