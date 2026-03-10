# backend/agents/web_agent.py

import os
import warnings
from langchain_groq import ChatGroq
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.prebuilt import create_react_agent

# Suppress the misleading deprecation warning
# create_react_agent in langchain.agents doesn't actually work yet
warnings.filterwarnings("ignore", category=DeprecationWarning)


def get_llm():
    # kimi-k2-instruct — best tool calling support on Groq currently
    return ChatGroq(
        api_key=os.getenv("GROQ_API_KEY"),
        model="moonshotai/kimi-k2-instruct",
        temperature=0.3
    )


def run_web_agent(query: str) -> str:
    llm = get_llm()

    # DuckDuckGo — free web search, no API key needed
    search = DuckDuckGoSearchRun()
    tools = [search]

    # ReAct agent — reasons through the problem, decides when to search
    # Thought → Action → Observation → Final Answer
    agent = create_react_agent(llm, tools)

    result = agent.invoke({"messages": [("human", query)]})

    # Last message in the list is always the final answer
    return result["messages"][-1].content