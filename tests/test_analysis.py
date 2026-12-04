
import pandas as pd
import matplotlib.pyplot as plt
import pytest

from src.analysis.tools import (
    dataset_overview,
    missing_value_report,
    statistical_summary,
    group_by_analysis,
    correlation_analysis,
    create_chart,
)


# FIXTURE: SAMPLE DATASET

@pytest.fixture
def sample_df():

    return pd.DataFrame({
        "product": ["Laptop", "Phone", "Tablet", "Laptop"],
        "region": ["North", "South", "West", "North"],
        "revenue": [50000, 30000, 20000, 40000],
        "quantity": [2, 3, 1, 2],
    })


# TEST 1: DATASET OVERVIEW

def test_dataset_overview(sample_df):

    result = dataset_overview(sample_df)

    assert result["total_rows"] == 4
    assert result["total_columns"] == 4

    assert "revenue" in result["numeric_columns"]

    assert "product" in result["categorical_columns"]


# TEST 2: MISSING VALUE ANALYSIS

def test_missing_value_report(sample_df):

    df = sample_df.copy()

    df.loc[0, "revenue"] = None

    result = missing_value_report(df)

    assert result["total_missing_values"] == 1

    assert len(result["columns_with_missing_values"]) == 1


# TEST 3: STATISTICAL SUMMARY

def test_statistical_summary(sample_df):

    result = statistical_summary(sample_df)

    assert result["revenue"]["mean"] == 35000

    assert result["quantity"]["mean"] == 2


# TEST 4: GROUP-BY ANALYSIS

def test_group_by_analysis(sample_df):

    result = group_by_analysis(
        sample_df,
        group_column="product",
        metric_column="revenue",
        aggregation="sum",
        top_n=2,
    )

    assert result[0]["product"] == "Laptop"

    assert result[0]["value"] == 90000


# TEST 5: CORRELATION ANALYSIS

def test_correlation_analysis(sample_df):

    result = correlation_analysis(sample_df)

    assert "revenue" in result

    assert "quantity" in result["revenue"]


# TEST 6: CHART GENERATION

def test_create_chart(sample_df):

    fig = create_chart(
        sample_df,
        chart_type="bar",
        x_column="product",
        y_column="revenue",
    )

    assert len(fig.axes) == 1

    plt.close(fig)


# TEST 7: IDENTIFIER DETECTION

def test_identifier_detection():

    df = pd.DataFrame({
        "CustomerID": [1001, 1002, 1003],
        "Quantity": [2, 5, 3],
        "UnitPrice": [10, 20, 30],
        "Age": [25, 30, 35],
    })

    result = dataset_overview(df)

    assert "CustomerID" in result["identifier_columns"]

    assert (
        "CustomerID"
        not in result["analysis_numeric_columns"]
    )

    assert "Quantity" in result["analysis_numeric_columns"]

    assert "UnitPrice" in result["analysis_numeric_columns"]


# TEST 8: IDENTIFIER EXCLUSION FROM STATISTICS

def test_identifier_exclusion_from_statistics():

    df = pd.DataFrame({
        "CustomerID": [1001, 1002, 1003],
        "Quantity": [2, 5, 3],
        "UnitPrice": [10, 20, 30],
    })

    result = statistical_summary(df)

    assert "CustomerID" not in result

    assert "Quantity" in result

    assert "UnitPrice" in result


# TEST 9: IDENTIFIER EXCLUSION FROM CORRELATION

def test_identifier_exclusion_from_correlation():

    df = pd.DataFrame({
        "CustomerID": [1001, 1002, 1003, 1004],
        "Quantity": [2, 5, 3, 7],
        "UnitPrice": [10, 20, 30, 40],
    })

    result = correlation_analysis(df)

    assert "CustomerID" not in result

    assert "Quantity" in result

    assert "UnitPrice" in result


# TEST 10: EXPLICIT IDENTIFIER ANALYSIS

def test_explicit_identifier_statistical_analysis():

    df = pd.DataFrame({
        "CustomerID": [1001, 1002, 1003],
        "Quantity": [2, 5, 3],
    })

    result = statistical_summary(
        df,
        columns=["CustomerID"],
    )

    assert "CustomerID" in result
