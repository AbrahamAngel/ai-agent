import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from tools import calculator, get_current_time, text_summarizer, word_counter, web_search
import json

load_dotenv()

# --- Define tool schemas (what the LLM sees) ---
tool_definitions = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a math expression. Use for any arithmetic, percentages, or calculations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression like '2 + 2' or '100 * 0.15'"}
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current date and time.",
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone": {"type": "string", "description": "Timezone (default UTC)"}
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "text_summarizer",
            "description": "Summarize a long piece of text into key points.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "The text to summarize"}
                },
                "required": ["text"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "word_counter",
            "description": "Count words, sentences, and characters in text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "The text to analyze"}
                },
                "required": ["text"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current information. Use for questions about recent events, facts, or anything you're not sure about.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"}
                },
                "required": ["query"]
            }
        }
    }
]

# --- Map tool names to actual functions ---
tool_map = {
    "calculator": calculator,
    "get_current_time": get_current_time,
    "text_summarizer": text_summarizer,
    "word_counter": word_counter,
    "web_search": web_search,
}

# --- Initialize LLM ---
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
).bind_tools(tool_definitions)

# --- Define Graph State ---
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

# --- Node 1: Agent thinks ---
def agent_node(state: AgentState):
    system = SystemMessage(content=(
        "You are a helpful assistant with access to tools. "
        "Use tools when needed. For simple greetings or conversation, reply directly."
    ))
    messages = [system] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}

# --- Node 2: Run the tool ---
def tool_node(state: AgentState):
    last_message = state["messages"][-1]
    results = []
    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        # Call the actual function
        if tool_name in tool_map:
            result = tool_map[tool_name](**tool_args)
        else:
            result = f"Error: Unknown tool '{tool_name}'"
        results.append(
            ToolMessage(content=result, tool_call_id=tool_call["id"])
        )
    return {"messages": results}

# --- Edge: Should we use a tool or end? ---
def should_use_tool(state: AgentState):
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return "end"

# --- Build the Graph ---
graph = StateGraph(AgentState)

# Add nodes
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)

# Add edges
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", should_use_tool, {"tools": "tools", "end": END})
graph.add_edge("tools", "agent")  # After tool runs, agent thinks again

# Compile
agent = graph.compile()


def run_agent(query: str) -> str:
    """Run the agent with a query and return the final answer."""
    result = agent.invoke({"messages": [HumanMessage(content=query)]})
    return result["messages"][-1].content


if __name__ == "__main__":
    # Quick test
    print("=== Calculator Test ===")
    print(run_agent("What is 245 * 38?"))
    print("\n=== Time Test ===")
    print(run_agent("What time is it right now?"))
    print("\n=== Direct Answer Test ===")
    print(run_agent("What is Python?"))
    print("\n=== Web Search Test ===")
    print(run_agent("Who is the current president of India?"))