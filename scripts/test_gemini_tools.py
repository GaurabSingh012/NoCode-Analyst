
import json

import pandas as pd

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from src.config import get_chat_model
from src.agent.tools import create_analysis_tools


# Create a small sample dataset.
df = pd.DataFrame({
    "product": ["Laptop", "Phone", "Tablet", "Laptop"],
    "region": ["North", "South", "West", "North"],
    "revenue": [50000, 30000, 20000, 40000],
    "quantity": [2, 3, 1, 2],
})


# Create tools connected to this dataset.
tools = create_analysis_tools(df)

# Create a mapping for executing requested tools.
tool_map = {tool.name: tool for tool in tools}

# Initialise Gemini.
model = get_chat_model()

# Give Gemini access to the tools.
model_with_tools = model.bind_tools(tools)


messages = [
    SystemMessage(
        content=(
            "You are a data analyst. "
            "Use the available tools for numerical calculations. "
            "Never invent dataset values."
        )
    ),
    HumanMessage(
        content=(
            "Use the analyze_by_group tool to find the "
            "top three products by total revenue. "
            "Group by product, use revenue as the metric "
            "and use sum as aggregation."
        )
    ),
]


# STEP 1: Ask Gemini to decide which tool to use.
ai_response = model_with_tools.invoke(messages)

print("\n--- GEMINI TOOL SELECTION ---")

if not ai_response.tool_calls:
    print("No tool was selected.")
    print(ai_response.content)
    raise SystemExit(1)

tool_messages = []

# STEP 2: Execute the requested tools locally.
for tool_call in ai_response.tool_calls:

    tool_name = tool_call["name"]
    tool_args = tool_call["args"]

    print("Selected tool:", tool_name)
    print("Arguments:", tool_args)

    selected_tool = tool_map.get(tool_name)

    if selected_tool is None:
        raise ValueError(f"Unknown tool: {tool_name}")

    result = selected_tool.invoke(tool_args)

    print("Tool result:", result)

    tool_messages.append(
        ToolMessage(
            content=json.dumps(result, default=str),
            tool_call_id=tool_call["id"]
        )
    )


# STEP 3: Return tool results to Gemini.
final_messages = [
    *messages,
    ai_response,
    *tool_messages
]

final_response = model.invoke(final_messages)

print("\n--- GEMINI FINAL RESPONSE ---")
print(final_response.content)
