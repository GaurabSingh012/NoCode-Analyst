
from langchain_core.messages import SystemMessage

from langgraph.graph import START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from src.config import get_chat_model
from src.agent.state import AgentState
from src.agent.tools import create_analysis_tools


def build_agent(df):
    """
    Build and compile the CSV Insight Agent
    for a particular uploaded DataFrame.
    """

    # 1. Create analytical tools for this dataset.
    tools = create_analysis_tools(df)

    # 2. Initialise Gemini.
    model = get_chat_model()

    # 3. Make tools available to Gemini.
    model_with_tools = model.bind_tools(tools)

    # 4. Give Gemini information about the dataset.
    dataset_info = (
        f"Rows: {len(df)}\n"
        f"Columns and data types: "
        f"{df.dtypes.astype(str).to_dict()}"
    )

    system_prompt = f"""
    You are an intelligent data analyst.

    Analyse the user's uploaded dataset by using
    the available Python tools.

    Dataset information:
    {dataset_info}

    Instructions:
    1. Use analytical tools for numerical calculations.
    2. Never invent data or calculation results.
    3. Select appropriate tools based on the request.
    4. You may call multiple tools if necessary.
    5. Interpret tool results before answering.
    6. If a request cannot be answered using available
       tools, clearly explain the limitation.
    7. Give clear and concise answers.
    """

    # 5. Define the Agent Node.
    def agent_node(state: AgentState):

        messages = [
            SystemMessage(content=system_prompt),
            *state["messages"]
        ]

        response = model_with_tools.invoke(messages)

        return {
            "messages": [response]
        }

    # 6. Create the graph.
    builder = StateGraph(AgentState)

    # Register nodes.
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(tools))

    # Define the starting point.
    builder.add_edge(START, "agent")

    # Decide whether to call tools or finish.
    builder.add_conditional_edges(
        "agent",
        tools_condition
    )

    # After executing tools, return to the agent.
    builder.add_edge("tools", "agent")

    # 7. Compile and return the executable graph.
    return builder.compile()
