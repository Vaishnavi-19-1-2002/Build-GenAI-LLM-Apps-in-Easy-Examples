import os
from langchain_community.chat_models import ChatOllama
import streamlit as st
from langchain_core.prompts import PromptTemplate
from langchain_openai.v1 import ChatOpenAI

# OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
# llm = ChatOpenAI(model="gpt-4.1", api_key = OPENAI_API_KEY)
llm = ChatOllama(model='llama2')
prompt_template = PromptTemplate(
    input_variables=['city', 'month', 'language', 'budget'],
    template="""
    Welcome to the {city} travel guide!
    If you're visiting in {month}, here's what you can do:
    1. Must-visit attractions.
    2. Local cuisine you must try.
    3. Useful phrases in {language}.
    4. Tips for traveling on a {budget} budget.
    Enjoy your trip!
    """
)

st.title("Travel Guide")
city = st.text_input("Enter a city: ")
month = st.text_input("Enter a month of travel: ")
language = st.text_input("Enter a language: ")
budget = st.selectbox("Travel Budget", ['Low', 'Medium', 'High'])

chain = prompt_template | llm

if city and month and language:
    response = chain.invoke({"city": city, "month": month, "language": language, "budget": budget})
    st.write(response.content)
