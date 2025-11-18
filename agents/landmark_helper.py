from langchain import hub
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
import streamlit as st
import base64
from langchain.agents import create_react_agent, AgentExecutor
from langchain_community.agent_toolkits.load_tools import load_tools

def encode_image(image_file):
        return base64.b64encode(image_file.read()).decode()

# OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
# llm = ChatOpenAI(model="gpt-4o", api_key=OPENAI_API_KEY)
llm = ChatOllama(model='llama2')
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant that can identify a landmark."),
        (
            "human",
            [
                {"type": "text", "text": "return the landmark name"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,""{image}",
                        "detail": "low",
                    },
                },
            ],
        ),
    ]
)

st.title("Landmark Helper")

chain = prompt | llm

uploaded_image = st.file_uploader("Upload your image", type=['jpg', 'png'])
question = st.text_input("Enter a question about the landmark")

task = None
if question:
    image = encode_image(uploaded_image)
    response = chain.invoke({'image': image})
    task = question + response.content

llm = ChatOllama(model='llama2')

prompt = hub.pull("hwchase17/react")

tools = load_tools(["wikipedia", "ddg-search"])

agents = create_react_agent(llm, tools, prompt)

agent_executor = AgentExecutor(agent=agents, tools=tools, verbose=True)

if task:
    response = agent_executor.invoke({'input': task + " without explaination"})
    st.write(response['output'])