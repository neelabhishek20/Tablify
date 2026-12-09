
import pandas as pd


def profile_dataset(df: pd.DataFrame) -> dict:
    """
    Analyze a dataset and generate a data quality profile.
    """

    total_cells = df.size

    missing_values = df.isnull().sum()
    duplicate_rows = df.duplicated().sum()

    profile = {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "total_cells": total_cells,

        "duplicate_rows": int(duplicate_rows),

        "missing_cells": int(missing_values.sum()),

        "missing_percentage": round(
            (missing_values.sum() / total_cells) * 100, 2
        ) if total_cells > 0 else 0,

        "memory_usage_mb": round(
            df.memory_usage(deep=True).sum() / (1024 ** 2), 2
        ),

        "columns": {}
    }

    for column in df.columns:

        profile["columns"][column] = {
            "data_type": str(df[column].dtype),

            "missing_values": int(df[column].isnull().sum()),

            "unique_values": int(df[column].nunique()),

            "missing_percentage": round(
                df[column].isnull().mean() * 100, 2
            )
        }

    return profile
