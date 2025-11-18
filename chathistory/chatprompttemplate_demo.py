import streamlit as st
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

# OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
# llm = ChatOpenAI(model="gpt-4.1", api_key = OPENAI_API_KEY)
llm = ChatOllama(model='llama2')
prompt_template = ChatPromptTemplate.from_messages(
    [
        ('system', 'You are Agile Coach. Answer any questions'
                   ' related to agile process'),
        ('human', '{input}')
    ]
)

st.title("Agile Guide")
input = st.text_input("Enter the question: ")

chain = prompt_template | llm

if input:
    response = chain.invoke({"input": input})
    st.write(response.content)
