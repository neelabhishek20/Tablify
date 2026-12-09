
import pandas as pd
from pathlib import Path


def load_dataset(file_path):
    """
    Load CSV or Excel datasets.

    Supports:
    1. Normal file paths
    2. Streamlit UploadedFile objects
    """

    # Handle Streamlit UploadedFile objects
    if hasattr(file_path, "read") and hasattr(file_path, "name"):

        extension = Path(file_path.name).suffix.lower()

        try:
            file_path.seek(0)

            if extension == ".csv":
                df = pd.read_csv(file_path)

            elif extension in [".xlsx", ".xls"]:
                df = pd.read_excel(file_path)

            else:
                raise ValueError(
                    f"Unsupported file format: {extension}"
                )

        except pd.errors.EmptyDataError:
            raise ValueError("The uploaded CSV file contains no data.")

        except pd.errors.ParserError as error:
            raise ValueError(f"Unable to parse CSV file: {error}")

    # Handle normal file paths
    else:

        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(
                f"File not found: {file_path}"
            )

        extension = file_path.suffix.lower()

        try:
            if extension == ".csv":
                df = pd.read_csv(file_path)

            elif extension in [".xlsx", ".xls"]:
                df = pd.read_excel(file_path)

            else:
                raise ValueError(
                    f"Unsupported file format: {extension}"
                )

        except pd.errors.EmptyDataError:
            raise ValueError("The CSV file contains no data.")

        except pd.errors.ParserError as error:
            raise ValueError(f"Unable to parse CSV file: {error}")

    if df.empty:
        raise ValueError("The uploaded dataset is empty.")

    return df
