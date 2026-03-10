# backend/graph/orchestrator.py

from langgraph.graph import StateGraph, END
from typing import TypedDict

# Import all 4 agents we built
from backend.agents.rag_agent import run_rag_agent
from backend.agents.summary_agent import run_summary_agent
from backend.agents.action_agent import run_action_agent
from backend.agents.web_agent import run_web_agent


# TypedDict defines the SHAPE of our state
# Every node in the graph receives this state and returns an updated version
class AgentState(TypedDict):
    query: str        # user's question
    agent: str        # which agent to call: "rag" | "summary" | "action" | "web"
    file_path: str    # path to uploaded document
    session_id: str   # user's session (for memory)
    result: str       # gets filled by whichever agent runs


# This function decides WHERE to route based on state["agent"]
# LangGraph calls this at the entry point to pick the first node
def route_agent(state: AgentState) -> str:
    return state["agent"]  # returns "rag", "summary", "action", or "web"


# Each node function:
# 1. Receives the full state
# 2. Calls the appropriate agent
# 3. Returns updated state with "result" filled in
# Note: {**state} spreads existing state, we just override "result"

def rag_node(state: AgentState) -> AgentState:
    result = run_rag_agent(state["query"], state["session_id"])
    return {**state, "result": result}

def summary_node(state: AgentState) -> AgentState:
    result = run_summary_agent(state["file_path"])
    return {**state, "result": result}

def action_node(state: AgentState) -> AgentState:
    result = run_action_agent(state["file_path"])
    return {**state, "result": result}

def web_node(state: AgentState) -> AgentState:
    result = run_web_agent(state["query"])
    return {**state, "result": result}


def build_graph():
    # Step 1: Create a StateGraph with our state shape
    graph = StateGraph(AgentState)

    # Step 2: Register all 4 nodes (name → function)
    graph.add_node("rag", rag_node)
    graph.add_node("summary", summary_node)
    graph.add_node("action", action_node)
    graph.add_node("web", web_node)

    # Step 3: Set conditional entry point
    # route_agent() runs first → its return value picks which node to enter
    graph.set_conditional_entry_point(route_agent, {
        "rag": "rag",
        "summary": "summary",
        "action": "action",
        "web": "web"
    })

    # Step 4: All nodes go straight to END (no loops needed here)
    graph.add_edge("rag", END)
    graph.add_edge("summary", END)
    graph.add_edge("action", END)
    graph.add_edge("web", END)

    # Step 5: Compile the graph into a runnable object
    return graph.compile()


# Build once at import time — reused for every request
orchestrator = build_graph()


### 🧠 LangGraph vs LangChain — now you can see the difference clearly:
#LangChain  → builds individual agents (RAG, Summary, Action, Web)
#LangGraph  → connects them into a graph, controls WHO runs WHEN