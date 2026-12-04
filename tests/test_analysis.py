
import pandas as pd
import matplotlib.pyplot as plt
import pytest

from src.analysis.tools import (
    dataset_overview,
    missing_value_report,
    statistical_summary,
    group_by_analysis,
    correlation_analysis,
    create_chart
)


@pytest.fixture
def sample_df():

    return pd.DataFrame({
        "product": ["Laptop", "Phone", "Tablet", "Laptop"],
        "region": ["North", "South", "West", "North"],
        "revenue": [50000, 30000, 20000, 40000],
        "quantity": [2, 3, 1, 2]
    })


def test_dataset_overview(sample_df):

    result = dataset_overview(sample_df)

    assert result["total_rows"] == 4
    assert result["total_columns"] == 4
    assert "revenue" in result["numeric_columns"]


def test_missing_value_report(sample_df):

    df = sample_df.copy()
    df.loc[0, "revenue"] = None

    result = missing_value_report(df)

    assert result["total_missing_values"] == 1


def test_statistical_summary(sample_df):

    result = statistical_summary(sample_df)

    assert result["revenue"]["mean"] == 35000


def test_group_by_analysis(sample_df):

    result = group_by_analysis(
        sample_df,
        group_column="product",
        metric_column="revenue",
        aggregation="sum",
        top_n=2
    )

    assert result[0]["product"] == "Laptop"
    assert result[0]["value"] == 90000


def test_correlation_analysis(sample_df):

    result = correlation_analysis(sample_df)

    assert "revenue" in result
    assert "quantity" in result["revenue"]


def test_create_chart(sample_df):

    fig = create_chart(
        sample_df,
        chart_type="bar",
        x_column="product",
        y_column="revenue"
    )

    assert len(fig.axes) == 1

    plt.close(fig)
