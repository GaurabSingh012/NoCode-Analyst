
from pathlib import Path
from uuid import uuid4
import pandas as pd
import matplotlib.pyplot as plt

from langchain_core.tools import tool

from src.analysis.tools import (
    dataset_overview,
    missing_value_report,
    statistical_summary,
    group_by_analysis,
    correlation_analysis,
    create_chart as build_chart,
)


def create_analysis_tools(df: pd.DataFrame):
    """
    Create LLM-accessible tools bound to the uploaded DataFrame.

    The DataFrame stays in our Python application.
    Gemini receives tool descriptions and arguments,
    not the entire original dataset.
    """

    @tool
    def inspect_dataset() -> dict:
        """Inspect the dataset and return its dimensions,
        column names, data types and numerical/categorical columns."""

        return dataset_overview(df)

    @tool
    def find_missing_values() -> dict:
        """Find missing values and calculate their percentages
        for every column in the uploaded dataset."""

        return missing_value_report(df)

    @tool
    def get_statistical_summary(
        columns: list[str] | None = None
    ) -> dict:
        """Calculate descriptive statistics such as mean, median,
        standard deviation, minimum and maximum.

        Optionally specify numerical columns to analyse.
        """

        return statistical_summary(df, columns)

    @tool
    def analyze_by_group(
        group_column: str,
        metric_column: str,
        aggregation: str = "sum",
        top_n: int = 5
    ) -> list[dict]:
        """Group the dataset by a column and aggregate a numerical
        metric.

        Supported aggregations: sum, mean, median, min, max, count.
        """

        return group_by_analysis(
            df,
            group_column,
            metric_column,
            aggregation,
            top_n
        )

    @tool
    def analyze_correlations(
        method: str = "pearson"
    ) -> dict:
        """Calculate correlations between numerical columns.

        Supported methods: pearson, spearman and kendall.
        """

        return correlation_analysis(df, method)

    @tool
    def generate_chart(
        chart_type: str,
        x_column: str,
        y_column: str | None = None
    ) -> dict:
        """Generate a chart from the uploaded dataset.

        Supported chart types: bar, line, scatter and histogram.
        For histograms, only x_column is required.
        """

        fig = build_chart(
            df,
            chart_type,
            x_column,
            y_column
        )

        output_dir = Path("data/generated")
        output_dir.mkdir(parents=True, exist_ok=True)

        chart_path = output_dir / f"chart_{uuid4().hex[:12]}.png"

        fig.savefig(
            chart_path,
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)

        return {
            "status": "success",
            "chart_path": str(chart_path)
        }

    return [
        inspect_dataset,
        find_missing_values,
        get_statistical_summary,
        analyze_by_group,
        analyze_correlations,
        generate_chart,
    ]
