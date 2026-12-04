
import hashlib
import json
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)

from src.ingestion.loader import load_dataset
from src.agent.graph import build_agent


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

# Transparent favicon to remove the default Streamlit tab logo.
blank_favicon = Image.new(
    "RGBA",
    (32, 32),
    (255, 255, 255, 0),
)

st.set_page_config(
    page_title="NoCode Analyst",
    page_icon=blank_favicon,
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==================================================
# 2. PROFESSIONAL LIGHT THEME
# ==================================================

st.html("""
<style>

/* ---------- Main application ---------- */

.stApp {
    background: #F5F7FB;
}

[data-testid="stHeader"] {
    background: rgba(245, 247, 251, 0.96);
}

.block-container {
    width: 100%;
    max-width: 1600px;
    margin: 0 auto;
    padding: 1.2rem clamp(1.2rem, 2.5vw, 2.5rem) 4rem;
}


/* ---------- Typography ---------- */

h1, h2, h3, h4 {
    color: #172033 !important;
    letter-spacing: -0.45px;
}

p {
    color: #334155;
}

[data-testid="stMarkdownContainer"] {
    color: #263449;
}


/* ---------- Sidebar ---------- */

[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #E1E7F0;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem;
}


/* ---------- Sidebar branding ---------- */

.brand-container {
    display: flex;
    align-items: center;
    gap: 11px;
    margin-bottom: 8px;
}

.brand-logo {
    width: 40px;
    height: 40px;
    flex-shrink: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #2563EB;
    color: #FFFFFF;
    border-radius: 10px;
    font-size: 16px;
    font-weight: 800;
}

.brand-title {
    color: #172033;
    font-size: 17px;
    font-weight: 800;
}

.brand-tagline {
    color: #475569;
    font-size: 11px;
    margin-top: 3px;
}


/* ---------- Sticky header ---------- */

/*
The header is inside a keyed Streamlit container.
It naturally respects the main content width.
No hardcoded sidebar offset or fixed left position.
*/

.st-key-nocode_header {
    position: sticky;
    top: 3rem;
    z-index: 1000;
    background: #F5F7FB;
    padding-top: 0.35rem;
    padding-bottom: 0.65rem;
}

.nocode-header-card {
    width: 100%;
    box-sizing: border-box;
    background: #FFFFFF;
    border: 1px solid #DCE4EF;
    border-left: 4px solid #2563EB;
    border-radius: 13px;
    padding: 13px 22px;
    box-shadow: 0 3px 14px rgba(23, 43, 77, 0.055);
}

.nocode-header-title {
    color: #172033;
    font-size: 25px;
    font-weight: 800;
    letter-spacing: -0.7px;
    line-height: 1.3;
}

.nocode-header-tagline {
    color: #334155;
    font-size: 12px;
    font-weight: 500;
    margin-top: 3px;
}


/* ---------- Section descriptions ---------- */

.section-description {
    color: #475569;
    font-size: 13px;
    margin-top: -6px;
    margin-bottom: 15px;
}


/* ---------- Dataset metrics ---------- */

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #DCE4EF;
    border-radius: 12px;
    padding: 17px 19px;
    box-shadow: 0 3px 10px rgba(15, 23, 42, 0.025);
}

[data-testid="stMetricLabel"] {
    color: #475569 !important;
    font-size: 12px !important;
    font-weight: 650 !important;
}

[data-testid="stMetricValue"] {
    color: #172033 !important;
    font-size: 25px !important;
    font-weight: 800 !important;
}


/* ---------- Content containers ---------- */

[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF;
    border-color: #DCE4EF !important;
    border-radius: 12px;
}


/* ---------- Tables ---------- */

[data-testid="stDataFrame"] {
    background: #FFFFFF;
    border: 1px solid #DCE4EF;
    border-radius: 10px;
    overflow: hidden;
}


/* ---------- Chat messages ---------- */

[data-testid="stChatMessage"] {
    background: #FFFFFF;
    border: 1px solid #DCE4EF;
    border-radius: 13px;
    padding: 16px 19px;
    margin-bottom: 13px;
    box-shadow: 0 2px 7px rgba(15, 23, 42, 0.025);
}


/* ---------- Chat input ---------- */

[data-testid="stChatInput"] {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 13px;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.045);
}


/* ---------- Buttons ---------- */

.stButton > button {
    border-radius: 9px;
    font-weight: 650;
    border-color: #CBD5E1;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    border-color: #2563EB;
    color: #1D4ED8;
}


/* ---------- Expanders ---------- */

[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid #DCE4EF;
    border-radius: 11px;
}


/* ---------- File uploader ---------- */

[data-testid="stFileUploader"] {
    background: #F8FAFD;
    border: 1px dashed #CBD5E1;
    border-radius: 11px;
    padding: 8px;
}


/* ---------- Dividers ---------- */

hr {
    border-color: #E1E7F0 !important;
}


/* ---------- Mobile ---------- */

@media (max-width: 768px) {

    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }

    .nocode-header-card {
        padding: 11px 15px;
    }

    .nocode-header-title {
        font-size: 21px;
    }

    .st-key-nocode_header {
        top: 3rem;
    }

}

</style>
""")


# ==================================================
# 3. SESSION STATE
# ==================================================

defaults = {
    "file_signature": None,
    "filename": None,
    "df": None,
    "agent": None,
    "agent_messages": [],
    "chat_history": [],
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


def reset_conversation():
    """Clear conversation while preserving the dataset."""

    st.session_state.agent_messages = []
    st.session_state.chat_history = []


# ==================================================
# 4. HELPER FUNCTIONS
# ==================================================

def extract_text(content):
    """Extract readable text from an LLM response."""

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        text_parts = []

        for block in content:

            if isinstance(block, dict):

                if block.get("type") == "text":
                    text_parts.append(block.get("text", ""))

            elif isinstance(block, str):
                text_parts.append(block)

        return "\n".join(text_parts)

    return str(content)


def extract_charts(messages):
    """Find charts generated during agent execution."""

    charts = []

    for message in messages:

        if not isinstance(message, ToolMessage):
            continue

        if message.name != "generate_chart":
            continue

        try:

            payload = (
                json.loads(message.content)
                if isinstance(message.content, str)
                else message.content
            )

            if not isinstance(payload, dict):
                continue

            chart_path = payload.get("chart_path")

            if (
                payload.get("status") == "success"
                and chart_path
                and Path(chart_path).is_file()
            ):
                charts.append(chart_path)

        except (ValueError, TypeError):
            continue

    return charts


def make_display_safe(df):
    """
    Prepare a preview copy for Streamlit rendering.

    Mixed-type object columns are converted to strings.
    The original DataFrame remains unchanged.
    """

    preview = df.head(15).copy()

    for column in preview.columns:

        if pd.api.types.is_object_dtype(preview[column]):
            preview[column] = preview[column].astype("string")

    return preview


def get_duplicate_count(df):
    """Calculate duplicate records safely."""

    try:
        return int(df.duplicated().sum())

    except (TypeError, ValueError):
        return None


def get_schema(df):
    """Generate general-purpose column information."""

    return pd.DataFrame({
        "Column": df.columns.tolist(),
        "Data Type": df.dtypes.astype(str).tolist(),
        "Non-null": df.notna().sum().tolist(),
        "Missing": df.isna().sum().tolist(),
    })


# ==================================================
# 5. SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown("""
    <div class="brand-container">
        <div class="brand-logo">A</div>
        <div>
            <div class="brand-title">NoCode Analyst</div>
            <div class="brand-tagline">
                Analyze your data without code
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("#### Dataset")

    uploaded_file = st.file_uploader(
        "Upload your dataset",
        type=["csv", "xlsx", "xls", "json"],
        help="Supported formats: CSV, Excel and JSON.",
    )

    st.caption("CSV · XLSX · XLS · JSON")

    st.divider()

    st.markdown("#### Workspace")

    if st.button(
        "Clear conversation",
        use_container_width=True,
        disabled=not bool(st.session_state.chat_history),
    ):

        reset_conversation()
        st.rerun()

    if st.session_state.filename:

        st.success("Dataset ready")

        st.caption(st.session_state.filename)

    st.divider()

    st.caption("Powered by Gemini and LangGraph")


# ==================================================
# 6. STICKY APPLICATION HEADER
# ==================================================

with st.container(key="nocode_header"):

    st.html("""
    <div class="nocode-header-card">
        <div class="nocode-header-title">
            NoCode Analyst
        </div>

        <div class="nocode-header-tagline">
            Analyze your data without code
        </div>
    </div>
    """)


# ==================================================
# 7. EMPTY STATE
# ==================================================

if uploaded_file is None:

    st.markdown("### Your data, better understood")

    st.markdown(
        '<div class="section-description">'
        'Upload a dataset to start exploring it with your AI analyst.'
        '</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:

        with st.container(border=True):

            st.markdown("#### Explore")

            st.caption(
                "Understand your dataset, inspect columns "
                "and identify data quality issues."
            )

    with col2:

        with st.container(border=True):

            st.markdown("#### Analyse")

            st.caption(
                "Calculate statistics, compare categories "
                "and discover relationships."
            )

    with col3:

        with st.container(border=True):

            st.markdown("#### Visualise")

            st.caption(
                "Generate charts and communicate "
                "important findings clearly."
            )

    st.info(
        "Get started by uploading a CSV, Excel or JSON file "
        "from the sidebar."
    )

    st.stop()


# ==================================================
# 8. LOAD DATASET AND BUILD AGENT
# ==================================================

file_bytes = uploaded_file.getvalue()

file_signature = hashlib.sha256(
    file_bytes
).hexdigest()


if file_signature != st.session_state.file_signature:

    try:

        with st.spinner(
            "Loading dataset and preparing your AI analyst..."
        ):

            uploaded_file.seek(0)

            df = load_dataset(uploaded_file)

            agent = build_agent(df)

            st.session_state.df = df
            st.session_state.agent = agent

            st.session_state.filename = uploaded_file.name
            st.session_state.file_signature = file_signature

            reset_conversation()

    except Exception as exc:

        st.error(f"Unable to load dataset: {exc}")
        st.stop()


df = st.session_state.df
agent = st.session_state.agent


# ==================================================
# 9. DATASET OVERVIEW
# ==================================================

missing_count = int(
    df.isnull().sum().sum()
)

duplicate_count = get_duplicate_count(df)

st.markdown("### Dataset Overview")

st.caption(
    f"Currently analysing: {st.session_state.filename}"
)

col1, col2, col3, col4 = st.columns(4, gap="medium")

with col1:

    st.metric(
        "Total Records",
        f"{len(df):,}",
    )

with col2:

    st.metric(
        "Total Columns",
        f"{len(df.columns):,}",
    )

with col3:

    st.metric(
        "Missing Values",
        f"{missing_count:,}",
    )

with col4:

    st.metric(
        "Duplicate Records",
        (
            f"{duplicate_count:,}"
            if duplicate_count is not None
            else "Unavailable"
        ),
    )


# ==================================================
# 10. DATASET PREVIEW
# ==================================================

st.markdown("### Explore Your Data")

st.markdown(
    '<div class="section-description">'
    'Inspect your uploaded dataset and understand its structure.'
    '</div>',
    unsafe_allow_html=True,
)

with st.expander(
    "Preview Uploaded Dataset",
    expanded=True,
):

    preview_df = make_display_safe(df)

    st.dataframe(
        preview_df,
        hide_index=True,
        width="stretch",
        height=300,
    )

    st.caption(
        f"Showing the first {min(15, len(df)):,} records "
        f"out of {len(df):,}."
    )


with st.expander("Data Quality and Missing Values"):

    missing_by_column = (
        df.isnull()
        .sum()
        .sort_values(ascending=False)
    )

    missing_by_column = (
        missing_by_column[missing_by_column > 0]
    )

    if missing_by_column.empty:

        st.success("No missing values detected.")

    else:

        missing_report = pd.DataFrame({
            "Column": missing_by_column.index,
            "Missing Count": missing_by_column.values,
            "Missing Percentage": (
                missing_by_column.values / len(df) * 100
            ).round(2),
        })

        st.dataframe(
            missing_report,
            hide_index=True,
            width="stretch",
        )

    if duplicate_count is not None:

        st.write(
            f"**Duplicate records:** {duplicate_count:,}"
        )


with st.expander("Column Information"):

    schema_df = get_schema(df)

    st.dataframe(
        schema_df,
        hide_index=True,
        width="stretch",
    )


with st.expander("Column Categories"):

    numeric_columns = (
        df.select_dtypes(include="number")
        .columns.tolist()
    )

    categorical_columns = (
        df.select_dtypes(
            include=["object", "category", "string"]
        )
        .columns.tolist()
    )

    datetime_columns = (
        df.select_dtypes(
            include=["datetime", "datetimetz"]
        )
        .columns.tolist()
    )

    st.markdown("**Numerical columns**")

    st.write(
        ", ".join(numeric_columns)
        if numeric_columns
        else "None detected."
    )

    st.markdown("**Categorical columns**")

    st.write(
        ", ".join(categorical_columns)
        if categorical_columns
        else "None detected."
    )

    st.markdown("**Date / Time columns**")

    st.write(
        ", ".join(datetime_columns)
        if datetime_columns
        else "None detected."
    )


# ==================================================
# 11. FULL-WIDTH CHAT SECTION
# ==================================================

st.divider()

st.markdown("### NoCode Analyst")

st.markdown(
    '<div class="section-description">'
    'Ask questions about your dataset. No Python or SQL required.'
    '</div>',
    unsafe_allow_html=True,
)


if not st.session_state.chat_history:

    with st.container(border=True):

        st.markdown("**Start exploring your dataset**")

        st.write(
            "Your AI analyst can inspect the data, "
            "calculate statistics, compare columns, "
            "identify patterns and generate visualisations."
        )

        st.caption(
            "Try asking: Give me an overview of this dataset."
        )


# Display conversation history.
for item in st.session_state.chat_history:

    with st.chat_message(item["role"]):

        st.markdown(item["content"])

        for chart_path in item.get("charts", []):

            if Path(chart_path).is_file():

                st.image(
                    chart_path,
                    caption="Generated analysis",
                    width="stretch",
                )


# Full-width chat input.
prompt = st.chat_input(
    "Ask anything about your data..."
)


# ==================================================
# 12. HANDLE USER QUESTIONS
# ==================================================

if prompt:

    st.session_state.chat_history.append({
        "role": "user",
        "content": prompt,
        "charts": [],
    })

    with st.chat_message("user"):

        st.markdown(prompt)

    with st.chat_message("assistant"):

        with st.spinner("Your AI analyst is working..."):

            try:

                input_messages = (
                    st.session_state.agent_messages
                    + [HumanMessage(content=prompt)]
                )

                result = agent.invoke(
                    {
                        "messages": input_messages
                    },
                    config={
                        "recursion_limit": 12
                    },
                )

                st.session_state.agent_messages = (
                    result["messages"]
                )

                new_messages = result["messages"][
                    len(input_messages):
                ]

                final_responses = [
                    message
                    for message in new_messages
                    if (
                        isinstance(message, AIMessage)
                        and not message.tool_calls
                    )
                ]

                if not final_responses:

                    raise RuntimeError(
                        "The agent did not generate a final response."
                    )

                answer = extract_text(
                    final_responses[-1].content
                )

                st.markdown(answer)

                charts = extract_charts(new_messages)

                for chart_path in charts:

                    st.image(
                        chart_path,
                        caption="Generated analysis",
                        width="stretch",
                    )

                with st.expander("Agent Execution Details"):

                    for message in new_messages:

                        if (
                            isinstance(message, AIMessage)
                            and message.tool_calls
                        ):

                            for call in message.tool_calls:

                                st.write(
                                    f"Selected tool: **{call['name']}**"
                                )

                                st.json(call["args"])

                        elif isinstance(message, ToolMessage):

                            st.write(
                                f"Executed: **{message.name}**"
                            )

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer,
                    "charts": charts,
                })

            except Exception as exc:

                error_message = (
                    f"Something went wrong: {exc}"
                )

                st.error(error_message)

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": error_message,
                    "charts": [],
                })
