from langchain_community.chat_models import ChatOllama
from langchain import hub
from langchain.agents import create_react_agent, AgentExecutor
from langchain_community.agent_toolkits.load_tools import load_tools
from streamlit import streamlit as st

llm = ChatOllama(model='llama2')

prompt = hub.pull("hwchase17/react")

tools = load_tools(["wikipedia", "ddg-search"])

agents = create_react_agent(llm, tools, prompt)

agent_executor = AgentExecutor(agent=agents, tools=tools, verbose=True)

st.title("AI Agent")
task = st.text_input("Assign me a task")

if task:
    response = agent_executor.invoke({'input': task})
    st.write(response['output'])