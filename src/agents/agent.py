# agent.py (FIXED FOR LANGCHAIN 0.3+)
from __future__ import annotations
import os
import json
from typing import Any, Dict

from dotenv import load_dotenv
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from src.agents.tools_agent import lgbm_fraud_tool, mlp_fraud_tool, rag_similar_tool
from src.core.config import GEMINI_API_KEY_ENV, GEMINI_MODEL_NAME
from langchain_core.prompts import MessagesPlaceholder
MessagesPlaceholder(variable_name="agent_scratchpad")
load_dotenv()

_cached_agent = None


# -------------------------------------------------------
#  LLM LOADER
# -------------------------------------------------------
def _build_llm():
    api_key = os.getenv(GEMINI_API_KEY_ENV)
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in environment")

    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL_NAME,
        temperature=0,
        google_api_key=api_key,
    )


# -------------------------------------------------------
#  PROMPT
# -------------------------------------------------------
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You have access to the following tools:\n{tools}\nTool names: {tool_names}\n"
     "You are a fraud-detection assistant.\n"
     "You may call tools to evaluate fraud risk.\n"
     "Always explain your reasoning using model outputs."
    ),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad")
])


# -------------------------------------------------------
#  TOOL DEFINITIONS (wrapped properly)
# -------------------------------------------------------
def _get_tools():
    return [
        Tool(
            name="lgbm_fraud_tool",
            func=lambda transaction: lgbm_fraud_tool(transaction),
            description="Scores a transaction using the primary LightGBM fraud model."
        ),
        Tool(
            name="mlp_fraud_tool",
            func=lambda transaction: mlp_fraud_tool(transaction),
            description="Scores a transaction using the MLP fraud model."
        ),
        Tool(
            name="rag_similar_tool",
            func=lambda transaction: rag_similar_tool(transaction, top_k=5),
            description="Retrieve similar transactions using TF-IDF RAG."
        ),
    ]


# -------------------------------------------------------
#  AGENT CREATION
# -------------------------------------------------------
def _build_agent():
    llm = _build_llm()
    tools = _get_tools()

    agent = create_react_agent(
        llm=llm,
        tools=tools,
        prompt=prompt
    )

    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True
    )
    return executor


def get_agent():
    global _cached_agent
    if _cached_agent is None:
        _cached_agent = _build_agent()
    return _cached_agent


# -------------------------------------------------------
#  RUNNER
# -------------------------------------------------------
def run_fraud_agent(transaction: Dict[str, Any], question: str):
    agent = get_agent()

    user_input = (
        f"Transaction data:\n{json.dumps(transaction, indent=2)}\n\n"
        f"Question: {question}"
    )

    # LangChain ReAct expects agent_scratchpad to be a list of messages
    result = agent.invoke({"input": user_input, "agent_scratchpad": []})
    return result["output"]
