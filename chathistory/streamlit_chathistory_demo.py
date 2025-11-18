import streamlit as st
from langchain_community.chat_models import ChatOllama
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableWithMessageHistory

# OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
# llm = ChatOpenAI(model="gpt-4.1", api_key = OPENAI_API_KEY)
llm = ChatOllama(model='llama2')
prompt_template = ChatPromptTemplate.from_messages(
    [
        ('system', 'You are Agile Coach. Answer any questions'
                   ' related to agile process'),
        MessagesPlaceholder(variable_name='chat_history'),
        ('human', '{input}')
    ]
)

chain = prompt_template | llm

history_for_chain = StreamlitChatMessageHistory()

chain_with_history = RunnableWithMessageHistory(chain, lambda session_id: history_for_chain, input_messages_key='input',
                                                history_messages_key='chat_history')

st.title("Agile Guide")

question = st.text_input("Enter the question: ")
if question:
    response = (chain_with_history.invoke({'input': question}, {'configurable': {'session_id': 'abc123'}}))
    st.write(response.content)

st.write('History')
st.write(history_for_chain)