import os
from langchain_community.chat_models import ChatOllama
import streamlit as st
from langchain_core.prompts import PromptTemplate

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
print(OPENAI_API_KEY)
llm = ChatOllama(model="llama2")
prompt_template = PromptTemplate(
    input_variables=['country', 'no_of_paras', 'language'],
    template="""
    You are an expert in traditional cuisines.
    You provide information about a specific dish from a specific country.
    Avoid giving information about fictional places. If the country is fictional
    or non-existent answer: I don't know.
    Answer the question: What is the traditional cuisine of {country}?
    Answer in {no_of_paras} short paras in {language}
    """
)

st.title("Cuisine Info")
country = st.text_input("Enter a country: ")
no_of_paras = st.number_input("Enter a number of params: ", min_value=1)

question = st.text_input("Enter a quest ion: ")

if question:
    response = llm.invoke(prompt_template.format(country=country, no_of_paras=no_of_paras, language=country))
    st.write(response.content)
