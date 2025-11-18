import streamlit as st
from langchain_openai import ChatOpenAI

st.title("Ask anything")

with st.sidebar:
    st.title("Provide your API key")
    OPENAI_API_KEY = st.text_input("OpenAI's API key", type="password")
if not OPENAI_API_KEY:
    st.info("Enter your OpenAI's API key to continue")
    st.stop()

llm = ChatOpenAI(model='gpt-4o', api_key=OPENAI_API_KEY)


question = st.text_input("Enter a question: ")

if question:
    response = llm.invoke(question)
    st.write(response.content)