from tavily import TavilyClient
from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
import os
import time
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# Initialize Tavily
tavily = TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)


import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    max_tokens=2048,
    api_key=os.getenv("GROQ_API_KEY")
)


a=llm.invoke("hello")
print(a)