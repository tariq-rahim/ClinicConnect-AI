from dotenv import load_dotenv
from langchain_groq import ChatGroq
from tools import toolsx

load_dotenv()
from langchain.chat_models import init_chat_model

llm = init_chat_model(
    "gemini-3.5-flash",
    model_provider="google_genai"
)
# llm = ChatGroq(
#      model="qwen/qwen3.8-27b",
#     temperature=0
# )


llm_with_tools = llm.bind_tools(toolsx)