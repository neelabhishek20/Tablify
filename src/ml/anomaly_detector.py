
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer


def detect_anomalies(
    df: pd.DataFrame,
    contamination: float = 0.05,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Detect unusual records using Isolation Forest.
    Returns a copy of the DataFrame with anomaly labels and scores.
    """

    if len(df) < 5:
        raise ValueError("At least 5 rows are required.")

    if not 0 < contamination <= 0.5:
        raise ValueError("Contamination must be greater than 0 and at most 0.5.")

    numerical_df = df.select_dtypes(include="number")
    numerical_df = numerical_df.dropna(axis=1, how="all")

    if numerical_df.empty:
        raise ValueError("No usable numerical columns found.")

    imputer = SimpleImputer(strategy="median")
    features = imputer.fit_transform(numerical_df)

    model = IsolationForest(
        contamination=contamination,
        random_state=random_state
    )

    predictions = model.fit_predict(features)
    scores = model.score_samples(features)

    result = df.copy()

    result["is_anomaly"] = predictions == -1
    result["anomaly_score"] = -scores

    return result
