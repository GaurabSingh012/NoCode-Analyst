# NoCode Analyst

<p align="center">
  <strong>Analyze your data without code.</strong>
</p>

<p align="center">
  An AI-powered data analyst that turns natural-language questions into data analysis, insights, and visualizations.
</p>

---

## Overview

**NoCode Analyst** is an AI-powered data analysis agent designed to make exploratory data analysis accessible to everyone, regardless of their programming experience.

Users can upload datasets in CSV, Excel, or JSON format and interact with them using natural language. Instead of manually writing Python or SQL queries, users simply ask questions about their data.

The application uses **Google Gemini** to understand user questions and select appropriate analysis tools, while **LangGraph** orchestrates the agent workflow and tool execution.

The analysis is performed using Pandas, with Matplotlib used to generate visualizations. Results are presented through an interactive Streamlit interface.

The goal is simple: make data analysis as easy as having a conversation.

## Key Features

### 1. Multi-Format Data Ingestion

Upload datasets in multiple formats:

- CSV (`.csv`)
- Excel (`.xlsx`, `.xls`)
- JSON (`.json`)

The ingestion module loads supported files into Pandas DataFrames for further analysis.

### 2. Natural-Language Data Analysis

Interact with your dataset using everyday language.

Users do not need to know Python, Pandas, or SQL to explore their data.

### 3. AI-Powered Tool Selection

Gemini interprets the user's question and determines which analysis operation is appropriate.

For example, a question about missing values can trigger the missing-value analysis tool, while a question comparing categories can trigger group-by analysis.

### 4. Agent Workflow with LangGraph

LangGraph manages the agent's execution workflow.

The agent receives the user's question, processes it, routes it to the relevant analysis tools, and uses the returned results to formulate an answer.

### 5. Data Analysis Tools

The project includes several reusable analysis operations:

| Analysis Tool | Description |
|---|---|
| Dataset Overview | Provides information about dataset dimensions and structure. |
| Missing Value Analysis | Identifies missing values and reports their distribution. |
| Statistical Summary | Generates descriptive statistics for numerical data. |
| Group-by Analysis | Aggregates numerical metrics across categorical groups. |
| Correlation Analysis | Examines relationships between numerical features. |
| Chart Creation | Generates visual representations of analytical results. |

### 6. Intelligent Numerical Column Handling

Not every numerical column represents a meaningful measurement.

For example, `CustomerID`, `InvoiceNo`, and other identifier columns may contain numbers but should not normally be treated as continuous numerical features.

The analysis module includes identifier-column detection to avoid incorrectly treating ID-like columns as meaningful numerical measurements.

### 7. Interactive Data Exploration

The Streamlit interface provides:

- Dataset upload.
- Dataset overview and key metrics.
- Data preview.
- Data-quality information.
- Column information.
- Natural-language chat interface.
- Analytical responses and visualizations.

---

## Technology Stack

| Technology | Role |
|---|---|
| Python | Core programming language |
| Streamlit | Web application and user interface |
| Pandas | Data manipulation and analysis |
| Google Gemini | Language understanding and tool selection |
| LangGraph | Agent workflow orchestration |
| Matplotlib | Data visualization |
| Pytest | Automated testing |
| Git & GitHub | Version control |

---

## System Architecture

The application separates data ingestion, analytical operations, and agent orchestration into different modules.

### Architecture Diagram

```mermaid
flowchart TD
    A[User] --> B[Streamlit Application]

    B --> C[Upload Dataset]
    C --> D[Data Ingestion Module]
    D --> E[Pandas DataFrame]

    B --> F[Natural Language Question]
    F --> G[Gemini Model]

    G --> H[LangGraph Agent]
    H --> I[Analysis Tools]

    E --> I

    I --> J[Analysis Results]
    J --> H

    H --> K[Final Response]
    K --> B

    B --> L[Visualizations]
```

### Request Processing Workflow

1. **User input:** The user uploads a dataset and asks a question through the Streamlit interface.
2. **Data ingestion:** The ingestion module reads the uploaded file and converts it into a Pandas DataFrame.
3. **Question interpretation:** Gemini processes the user's natural-language question.
4. **Tool selection:** The model determines which analysis operation is relevant.
5. **Workflow orchestration:** LangGraph manages the agent's execution and tool invocation.
6. **Analysis execution:** The selected tools operate on the dataset and return analytical results.
7. **Response generation:** The agent uses the analysis results to formulate a response.
8. **Visualization:** Where appropriate, the application presents graphical results alongside the analysis.

---

## Project Structure

```text
agentic-data-analyst/
│
├── app.py
│
├── requirements.txt
├── .env.example
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   │
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── graph.py
│   │   ├── state.py
│   │   └── tools.py
│   │
│   ├── analysis/
│   │   ├── __init__.py
│   │   └── tools.py
│   │
│   └── ingestion/
│       ├── __init__.py
│       └── loader.py
│
├── scripts/
│   ├── __init__.py
│   ├── test_gemini_tools.py
│   └── test_langgraph_agent.py
│
├── tests/
│   ├── __init__.py
│   ├── test_analysis.py
│   └── test_loader.py
│
├── data/
│   └── uploads/
│
└── .streamlit/
    └── config.toml
```

### Module Responsibilities

**`app.py`**

Main Streamlit application. Handles the user interface, dataset interaction, and communication with the agent.

**`src/ingestion/loader.py`**

Handles loading supported dataset formats into Pandas DataFrames.

**`src/analysis/tools.py`**

Contains the core data-analysis functionality, including dataset overview, missing-value reporting, statistical summaries, group-by analysis, correlation analysis, and chart creation.

**`src/agent/state.py`**

Defines the state used by the agent workflow.

**`src/agent/graph.py`**

Defines the LangGraph agent workflow and orchestrates its execution.

**`src/agent/tools.py`**

Connects the agent with the available data-analysis tools.

**`src/config.py`**

Handles application configuration.

**`scripts/`**

Contains standalone scripts for testing Gemini tool selection and LangGraph agent behaviour.

**`tests/`**

Contains automated tests for data ingestion and analysis functionality.

---

## Example Questions

Once a dataset is uploaded, users can ask questions such as:

**Dataset Exploration**
- Give me an overview of this dataset.
- How many rows and columns does it contain?
- Which columns are available?

**Data Quality**
- Which columns contain missing values?
- Show me the missing-value distribution.
- Are there any data-quality issues?

**Statistical Analysis**
- Generate a statistical summary of the numerical columns.
- What are the average, minimum, and maximum values?

**Group-by Analysis**
- Compare the total quantity across different countries.
- Which categories have the highest average values?

**Correlation Analysis**
- Identify correlations between numerical features.
- Which numerical features are strongly related?

**Visualization**
- Create a chart comparing a metric across categories.
- Visualize the relationship between numerical features.

The exact results depend on the columns and data available in the uploaded dataset.

---

## Getting Started

### Prerequisites

- Python 3.10 or later.
- A Google Gemini API key.
- Git.

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/nocode-analyst.git

cd nocode-analyst
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment.

**Linux / macOS**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a local environment file:

```bash
cp .env.example .env
```

Add your Gemini API key using the environment variable name specified in `.env.example`.

Keep your API key private. Never commit `.env` to GitHub.

### 5. Start the Application

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

---

## Testing

The project includes automated tests for its ingestion and analysis modules.

Run the complete test suite:

```bash
pytest
```

Standalone scripts are also available for testing the Gemini integration and LangGraph agent:

**Test Gemini tool selection**

```bash
python scripts/test_gemini_tools.py
```

**Test LangGraph agent**

```bash
python scripts/test_langgraph_agent.py
```

---

## Design Principles

The project follows a modular architecture to keep its components independent and maintainable.

- **Separation of concerns:** Data ingestion, analysis, and agent orchestration are implemented in separate modules.
- **Reusable analysis operations:** Analysis functionality is separated from the conversational agent.
- **Tool-driven reasoning:** The language model selects from available analysis tools instead of relying on unrestricted code generation.
- **Dataset independence:** Analysis operations are designed to work with different datasets rather than depending on a particular dataset's column names.
- **Testability:** Core ingestion and analysis functionality has dedicated automated tests.

---

## Future Improvements

Potential areas for further development include:

- Support for larger datasets and additional file formats.
- Advanced exploratory data analysis.
- More sophisticated multi-step analytical workflows.
- Interactive chart customization.
- Exporting insights and analysis reports.
- Improved error handling and agent evaluation.
- Additional analytical and statistical tools.

---

## Author

**Gaurab Kushwaha**

B.Tech in Artificial Intelligence and Machine Learning

GitHub: [GaurabSingh012](https://github.com/GaurabSingh012)

---

<p align="center">
  Built with Python, Gemini, and LangGraph.
</p>