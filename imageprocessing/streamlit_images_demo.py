from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
import streamlit as st
import base64

def encode_image(image_file):
        return base64.b64encode(image_file.read()).decode()

# OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
# llm = ChatOpenAI(model="gpt-4o", api_key=OPENAI_API_KEY)
llm = ChatOllama(model='llama2')
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant that can describe images."),
        (
            "human",
            [
                {"type": "text", "text": "{input}"},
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

chain = prompt | llm

uploaded_image = st.file_uploader("Upload your image", type=['jpg', 'png'])
question = st.text_input("Enter a question")

if question:
    image = encode_image(uploaded_image)
    response = chain.invoke({'input': question, 'image': image})
    st.write(response.content)