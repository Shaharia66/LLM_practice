from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

# ✅ Create AI model
llm = ChatGroq(
    api_key="GROQ_API_KEY",
    model="llama-3.3-70b-versatile"
)

# ✅ Send message
response = llm.invoke([
    SystemMessage(content="You are a helpful assistant"),
    HumanMessage(content="Hello! Who are you?")
])

print(response.content)