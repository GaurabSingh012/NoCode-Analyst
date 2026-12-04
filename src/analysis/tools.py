
import re
import json

import pandas as pd
import matplotlib.pyplot as plt


# ==================================================
# HELPER 1: IDENTIFIER DETECTION
# ==================================================

def _is_identifier_column(column: str) -> bool:
    """
    Identify columns that likely represent IDs or identifiers.

    This is a heuristic based on column names.
    """

    original_name = str(column).strip()

    name = "".join(
        char.lower()
        for char in original_name
        if char.isalnum()
    )

    known_identifiers = {
        "id",
        "customerid",
        "userid",
        "productid",
        "orderid",
        "transactionid",
        "invoiceid",
        "invoiceno",
        "invoicenumber",
        "stockcode",
        "sku",
        "zipcode",
        "postalcode",
        "phonenumber",
        "serialnumber",
        "accountnumber",
    }

    if name in known_identifiers:
        return True

    # Detect common formats such as customer_id,
    # customer id, CustomerID and customerId.
    separated_id = re.search(
        r"(?:^|[_\s-])id$",
        original_name,
        flags=re.IGNORECASE
    )

    camel_case_id = original_name.endswith(("ID", "Id"))

    return bool(separated_id or camel_case_id)


# ==================================================
# HELPER 2: DATAFRAME VALIDATION
# ==================================================

def _validate_dataframe(df: pd.DataFrame):
    """Validate the input dataset before analysis."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input must be a Pandas DataFrame."
        )

    if df.empty:
        raise ValueError(
            "Dataset is empty."
        )

    if not df.columns.is_unique:
        raise ValueError(
            "Dataset contains duplicate column names."
        )


# ==================================================
# TOOL 1: DATASET OVERVIEW
# ==================================================

def dataset_overview(df: pd.DataFrame) -> dict:
    """
    Return structural information about a dataset.

    Also identifies likely identifier columns and
    numerical columns suitable for default analysis.
    """

    _validate_dataframe(df)

    # Identify all numerical columns.
    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    # Identify categorical columns.
    categorical_columns = df.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    # Detect identifier columns.
    identifier_columns = [
        col
        for col in df.columns
        if _is_identifier_column(col)
    ]

    # Numerical columns excluding identifiers.
    analysis_numeric_columns = [
        col
        for col in numeric_columns
        if not _is_identifier_column(col)
    ]

    return {
        "total_rows": len(df),
        "total_columns": len(df.columns),

        "columns": df.columns.tolist(),

        "data_types": df.dtypes.astype(str).to_dict(),

        "numeric_columns": numeric_columns,

        "categorical_columns": categorical_columns,

        "identifier_columns": identifier_columns,

        "analysis_numeric_columns": analysis_numeric_columns,
    }


# ==================================================
# TOOL 2: MISSING VALUE ANALYSIS
# ==================================================

def missing_value_report(df: pd.DataFrame) -> dict:
    """Identify missing values and their percentages."""

    _validate_dataframe(df)

    missing_count = df.isnull().sum()

    report = []

    for column, count in missing_count.items():

        if count > 0:

            percentage = (count / len(df)) * 100

            report.append({
                "column": column,
                "missing_count": int(count),
                "missing_percentage": round(percentage, 2)
            })

    return {
        "total_missing_values": int(missing_count.sum()),

        "columns_with_missing_values": report
    }


# ==================================================
# TOOL 3: STATISTICAL SUMMARY
# ==================================================

def statistical_summary(
    df: pd.DataFrame,
    columns: list[str] | None = None
) -> dict:
    """
    Calculate descriptive statistics for numerical columns.

    Identifier columns are excluded by default.
    Explicitly requested columns can still be analysed.
    """

    _validate_dataframe(df)

    # Automatically select meaningful numerical columns.
    if columns is None:

        columns = [
            col
            for col in df.select_dtypes(include="number").columns
            if not _is_identifier_column(col)
        ]

    if not columns:
        raise ValueError(
            "No suitable numerical columns available for analysis."
        )

    # Validate column names.
    missing_columns = [
        col for col in columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Columns not found: {missing_columns}"
        )

    # Ensure all selected columns are numerical.
    non_numeric = [
        col
        for col in columns
        if not pd.api.types.is_numeric_dtype(df[col])
    ]

    if non_numeric:
        raise ValueError(
            f"Statistical summary requires numeric columns: {non_numeric}"
        )

    return (
        df[columns]
        .describe()
        .round(2)
        .to_dict()
    )


# ==================================================
# TOOL 4: GROUP-BY ANALYSIS
# ==================================================

def group_by_analysis(
    df: pd.DataFrame,
    group_column: str,
    metric_column: str,
    aggregation: str = "sum",
    top_n: int = 5
) -> list[dict]:
    """
    Perform grouped aggregation and return top results.
    """

    _validate_dataframe(df)

    if group_column not in df.columns:
        raise ValueError(
            f"Column not found: {group_column}"
        )

    if metric_column not in df.columns:
        raise ValueError(
            f"Column not found: {metric_column}"
        )

    allowed_aggregations = {
        "sum", "mean", "median", "min", "max", "count"
    }

    if aggregation not in allowed_aggregations:
        raise ValueError(
            f"Aggregation must be one of: {allowed_aggregations}"
        )

    if top_n < 1:
        raise ValueError(
            "top_n must be at least 1."
        )

    if (
        aggregation != "count"
        and not pd.api.types.is_numeric_dtype(df[metric_column])
    ):
        raise ValueError(
            "Metric column must contain numerical data."
        )

    result = (
        df.groupby(group_column, dropna=False)[metric_column]
        .agg(aggregation)
        .reset_index(name="value")
        .sort_values("value", ascending=False)
        .head(top_n)
    )

    # Convert the result into JSON-compatible Python objects.
    return json.loads(
        result.to_json(orient="records")
    )


# ==================================================
# TOOL 5: CORRELATION ANALYSIS
# ==================================================

def correlation_analysis(
    df: pd.DataFrame,
    method: str = "pearson"
) -> dict:
    """
    Calculate correlations between meaningful numerical columns.

    Identifier columns are excluded automatically.
    """

    _validate_dataframe(df)

    allowed_methods = {
        "pearson",
        "spearman",
        "kendall"
    }

    if method not in allowed_methods:
        raise ValueError(
            f"Method must be one of: {allowed_methods}"
        )

    # Select numerical columns excluding identifiers.
    numeric_columns = [
        col
        for col in df.select_dtypes(include="number").columns
        if not _is_identifier_column(col)
    ]

    numeric_df = df[numeric_columns]

    if numeric_df.shape[1] < 2:
        raise ValueError(
            "At least two suitable numerical columns are required."
        )

    return (
        numeric_df
        .corr(method=method)
        .round(3)
        .to_dict()
    )


# ==================================================
# TOOL 6: CHART GENERATION
# ==================================================

def create_chart(
    df: pd.DataFrame,
    chart_type: str,
    x_column: str,
    y_column: str | None = None
):
    """Generate a Matplotlib chart from the dataset."""

    _validate_dataframe(df)

    if x_column not in df.columns:
        raise ValueError(
            f"Column not found: {x_column}"
        )

    allowed_charts = {
        "bar",
        "line",
        "scatter",
        "histogram"
    }

    if chart_type not in allowed_charts:
        raise ValueError(
            f"Chart type must be one of: {allowed_charts}"
        )

    if chart_type == "histogram":

        if not pd.api.types.is_numeric_dtype(df[x_column]):
            raise ValueError(
                "Histogram requires a numerical column."
            )

        fig, ax = plt.subplots(figsize=(9, 5))

        ax.hist(
            df[x_column].dropna(),
            bins=20
        )

        ax.set_xlabel(x_column)
        ax.set_ylabel("Frequency")

    else:

        if y_column is None:
            raise ValueError(
                "A y_column is required for this chart."
            )

        if y_column not in df.columns:
            raise ValueError(
                f"Column not found: {y_column}"
            )

        if not pd.api.types.is_numeric_dtype(df[y_column]):
            raise ValueError(
                "Y column must be numerical."
            )

        data = df[
            [x_column, y_column]
        ].dropna()

        fig, ax = plt.subplots(figsize=(9, 5))

        if chart_type == "bar":

            grouped = (
                data.groupby(x_column)[y_column]
                .sum()
                .sort_values(ascending=False)
                .head(20)
            )

            grouped.plot(
                kind="bar",
                ax=ax
            )

        elif chart_type == "line":

            data = data.sort_values(x_column)

            ax.plot(
                data[x_column],
                data[y_column]
            )

        elif chart_type == "scatter":

            ax.scatter(
                data[x_column],
                data[y_column]
            )

        ax.set_xlabel(x_column)
        ax.set_ylabel(y_column)

    ax.set_title(
        f"{chart_type.title()} Chart"
    )

    fig.tight_layout()

    return fig
