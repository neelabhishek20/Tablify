
import pandas as pd


def clean_dataset(df: pd.DataFrame) -> tuple:
    """
    Clean a dataset without modifying the original DataFrame.
    """

    cleaned_df = df.copy()

    report = {
        "duplicates_removed": 0,
        "missing_values_filled": 0
    }

    # 1. Remove duplicate rows
    initial_rows = len(cleaned_df)

    cleaned_df = cleaned_df.drop_duplicates()

    report["duplicates_removed"] = (
        initial_rows - len(cleaned_df)
    )

    # 2. Handle missing values
    for column in cleaned_df.columns:

        missing_count = int(cleaned_df[column].isnull().sum())

        if missing_count == 0:
            continue

        if pd.api.types.is_numeric_dtype(cleaned_df[column]):

            fill_value = cleaned_df[column].median()

        else:

            mode_values = cleaned_df[column].mode()

            if mode_values.empty:
                continue

            fill_value = mode_values.iloc[0]

        cleaned_df[column] = cleaned_df[column].fillna(fill_value)

        report["missing_values_filled"] += missing_count

    return cleaned_df, report
