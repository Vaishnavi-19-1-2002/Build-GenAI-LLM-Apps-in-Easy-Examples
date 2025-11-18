import os
from langchain_community.chat_models import ChatOllama
import streamlit as st
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
# llm = ChatOpenAI(model="gpt-4.1", api_key = OPENAI_API_KEY)
llm = ChatOllama(model="llama2")
title_prompt = PromptTemplate(
    input_variables=['topic'],
    template="""
    You are an experienced speech writer.
    You need to craft an impactful title for a speech
    on the following topic: {topic}
    Answer exactly with one title. 
    """
)

speech_prompt = PromptTemplate(
    input_variables=['title', 'emotion'],
    template="""
    You need to write a powerful speech of 350 words
    for the following title: {title}
    Format the output with JSON object of 2 keys: 'title', 'speech' and fill them
    with the respective values
    """
)

first_chain = title_prompt | llm | StrOutputParser() | (lambda title : (st.write(title), title)[1])
second_chain = speech_prompt | llm | JsonOutputParser()
final_chain = first_chain | (lambda title:{"title" : title, emotion: emotion}) | second_chain


st.title("Speech Generator")
topic = st.text_input("Enter a topic: ")
emotion = st.text_input("Enter a emotion: ")

if topic and emotion:
    response = final_chain.invoke({"topic": topic})
    st.write(response)
    st.write(response['title'])
