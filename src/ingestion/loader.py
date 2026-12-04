
from pathlib import Path

import pandas as pd


SUPPORTED_FORMATS = {".csv", ".xlsx", ".xls", ".json"}


def load_dataset(source) -> pd.DataFrame:
    """
    Load a CSV, Excel, or JSON file into a Pandas DataFrame.

    Accepts a file path or a file-like object with a filename,
    such as Streamlit's UploadedFile.
    """

    # Get the filename from the uploaded file or file path.
    filename = getattr(source, "name", source)

    # Extract the extension and convert it to lowercase.
    extension = Path(str(filename)).suffix.lower()

    # Reject unsupported file formats.
    if extension not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported file format: {extension}. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_FORMATS))}"
        )

    # Reset the file pointer before reading.
    if hasattr(source, "seek"):
        source.seek(0)

    try:
        if extension == ".csv":
            df = pd.read_csv(source)

        elif extension in {".xlsx", ".xls"}:
            # Reads the first worksheet by default.
            df = pd.read_excel(source)

        elif extension == ".json":
            # Supports common tabular JSON structures.
            df = pd.read_json(source)

    except Exception as exc:
        raise ValueError(
            f"Could not read the uploaded file: {exc}"
        ) from exc

    # Validate that the dataset contains data.
    if df.empty:
        raise ValueError("The uploaded dataset is empty.")

    return df
