
import pandas as pd

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage,
)

from src.agent.graph import build_agent


# Create sample sales data.
df = pd.DataFrame({
    "product": ["Laptop", "Phone", "Tablet", "Laptop"],
    "region": ["North", "South", "West", "North"],
    "revenue": [50000, 30000, 20000, 40000],
    "quantity": [2, 3, 1, 2],
})


# Build the LangGraph agent.
agent = build_agent(df)


# Ask a question that requires analytical tools.
question = """
Analyse this dataset.

1. Find the top three products by total revenue.
2. Check whether any columns have missing values.
3. Summarise both findings.
"""

result = agent.invoke(
    {
        "messages": [
            HumanMessage(content=question)
        ]
    },
    config={
        "recursion_limit": 12
    }
)


# Display the execution trace.
print("\n========== AGENT EXECUTION ==========")

for message in result["messages"]:

    if isinstance(message, AIMessage) and message.tool_calls:
        for call in message.tool_calls:
            print(f"\nAgent selected: {call['name']}")
            print("Arguments:", call["args"])

    elif isinstance(message, ToolMessage):
        print(f"\nTool executed: {message.name}")
        print("Tool result:", message.content)


# Extract the final response.
final_message = result["messages"][-1]
content = final_message.content

print("\n========== FINAL ANSWER ==========")

if isinstance(content, str):
    print(content)

elif isinstance(content, list):
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            print(block["text"])

else:
    print(content)
