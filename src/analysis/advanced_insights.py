
import pandas as pd


def generate_advanced_insights(df: pd.DataFrame) -> dict:
    """
    Generate advanced statistical insights from a dataset.

    Features:
    1. Dataset overview
    2. Numerical analysis
    3. Categorical analysis
    4. IQR-based outlier detection
    5. Correlation analysis
    6. Automatic observations
    """

    if df is None or not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if df.empty:
        raise ValueError("Cannot analyse an empty dataset.")

    result = {
        "overview": {},
        "numerical_insights": {},
        "categorical_insights": {},
        "outlier_analysis": {},
        "correlation_insights": [],
        "observations": []
    }

    # ==========================================
    # 1. DATASET OVERVIEW
    # ==========================================

    total_rows = len(df)
    total_columns = len(df.columns)
    missing_cells = int(df.isnull().sum().sum())
    duplicate_rows = int(df.duplicated().sum())

    memory_usage = round(
        df.memory_usage(deep=True).sum() / (1024 ** 2), 3
    )

    result["overview"] = {
        "total_rows": total_rows,
        "total_columns": total_columns,
        "missing_cells": missing_cells,
        "duplicate_rows": duplicate_rows,
        "memory_usage_mb": memory_usage
    }

    result["observations"].append(
        f"The dataset contains {total_rows:,} rows "
        f"and {total_columns} columns."
    )

    if missing_cells > 0:
        result["observations"].append(
            f"The dataset contains {missing_cells:,} missing cells. "
            "Data cleaning is recommended."
        )
    else:
        result["observations"].append(
            "The dataset contains no missing values."
        )

    if duplicate_rows > 0:
        result["observations"].append(
            f"{duplicate_rows:,} duplicate rows were found."
        )
    else:
        result["observations"].append(
            "No duplicate rows were detected."
        )

    # ==========================================
    # 2. NUMERICAL ANALYSIS
    # ==========================================

    numeric_df = df.select_dtypes(include="number")

    for column in numeric_df.columns:

        series = numeric_df[column].dropna()

        if series.empty:
            continue

        mean_value = float(series.mean())
        median_value = float(series.median())
        std_value = (
            float(series.std()) if len(series) > 1 else 0.0
        )

        min_value = float(series.min())
        max_value = float(series.max())

        result["numerical_insights"][column] = {
            "mean": round(mean_value, 2),
            "median": round(median_value, 2),
            "standard_deviation": round(std_value, 2),
            "minimum": round(min_value, 2),
            "maximum": round(max_value, 2),
            "unique_values": int(series.nunique())
        }

        result["observations"].append(
            f"{column} has an average of {mean_value:,.2f}, "
            f"with values ranging from {min_value:,.2f} "
            f"to {max_value:,.2f}."
        )

    if not result["numerical_insights"]:
        result["observations"].append(
            "No numerical columns were available for statistical analysis."
        )

    # ==========================================
    # 3. CATEGORICAL ANALYSIS
    # ==========================================

    categorical_df = df.select_dtypes(
        include=["object", "category", "string"]
    )

    for column in categorical_df.columns:

        series = categorical_df[column].dropna()

        if series.empty:
            continue

        counts = series.value_counts()
        top_category = str(counts.index[0])
        top_count = int(counts.iloc[0])

        distribution = {
            str(category): int(count)
            for category, count in counts.items()
        }

        result["categorical_insights"][column] = {
            "unique_categories": int(series.nunique()),
            "most_frequent_category": top_category,
            "most_frequent_count": top_count,
            "category_distribution": distribution
        }

        result["observations"].append(
            f"In {column}, '{top_category}' is the most frequent "
            f"category, appearing {top_count} times."
        )

    if not result["categorical_insights"]:
        result["observations"].append(
            "No categorical columns were available for analysis."
        )

    # ==========================================
    # 4. OUTLIER DETECTION USING IQR
    # ==========================================

    for column in numeric_df.columns:

        series = numeric_df[column].dropna()

        if len(series) < 4 or series.nunique() < 2:
            continue

        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))

        iqr = q3 - q1

        if iqr == 0:
            continue

        lower_bound = q1 - (1.5 * iqr)
        upper_bound = q3 + (1.5 * iqr)

        outliers = series[
            (series < lower_bound) |
            (series > upper_bound)
        ]

        result["outlier_analysis"][column] = {
            "q1": round(q1, 2),
            "q3": round(q3, 2),
            "iqr": round(iqr, 2),
            "lower_bound": round(lower_bound, 2),
            "upper_bound": round(upper_bound, 2),
            "outlier_count": int(len(outliers)),
            "outlier_values": [
                float(value) for value in outliers.tolist()
            ]
        }

        if not outliers.empty:
            result["observations"].append(
                f"{column} contains {len(outliers)} potential "
                "outlier(s) according to the IQR method."
            )
        else:
            result["observations"].append(
                f"No potential outliers were detected in {column} "
                "using the IQR method."
            )

    # ==========================================
    # 5. CORRELATION ANALYSIS
    # ==========================================

    if len(numeric_df.columns) >= 2:

        correlation_matrix = numeric_df.corr()

        columns = correlation_matrix.columns

        for i in range(len(columns)):

            for j in range(i + 1, len(columns)):

                column1 = columns[i]
                column2 = columns[j]

                correlation = correlation_matrix.loc[
                    column1, column2
                ]

                if pd.isna(correlation):
                    continue

                if abs(correlation) >= 0.7:

                    if correlation > 0:
                        relationship = "Strong Positive"
                    else:
                        relationship = "Strong Negative"

                    result["correlation_insights"].append({
                        "column_1": column1,
                        "column_2": column2,
                        "correlation": round(float(correlation), 3),
                        "relationship": relationship
                    })

                    result["observations"].append(
                        f"{column1} and {column2} have a "
                        f"{relationship.lower()} correlation "
                        f"of {correlation:.2f}."
                    )

    if not result["correlation_insights"]:
        result["observations"].append(
            "No strong correlations were found between numerical columns."
        )

    return result
