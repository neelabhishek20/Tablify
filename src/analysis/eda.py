
import pandas as pd


def generate_eda_report(df: pd.DataFrame) -> dict:
    """
    Generate an Exploratory Data Analysis report.
    """

    report = {}

    # 1. Numerical column analysis
    numerical_df = df.select_dtypes(include="number")

    if not numerical_df.empty:

        report["numerical_summary"] = (
            numerical_df.describe().round(2).to_dict()
        )

        report["correlation"] = (
            numerical_df.corr().round(2).to_dict()
        )

    else:
        report["numerical_summary"] = {}
        report["correlation"] = {}

    # 2. Categorical column analysis
    categorical_df = df.select_dtypes(
        include=["object", "category", "string"]
    )

    categorical_summary = {}

    for column in categorical_df.columns:

        categorical_summary[column] = (
            categorical_df[column]
            .value_counts(dropna=False)
            .to_dict()
        )

    report["categorical_summary"] = categorical_summary

    # 3. Overall dataset information
    report["dataset_shape"] = {
        "rows": len(df),
        "columns": len(df.columns)
    }

    return report
