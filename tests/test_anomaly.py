
import pandas as pd
from src.ml.anomaly_detector import detect_anomalies


def test_anomaly_detection():
    data = {
        "Age": [21, 22, 23, 21, 22, 24, 23, 22, 21, 90],
        "Salary": [
            30000, 32000, 31000, 33000, 30000,
            34000, 32000, 31000, 30000, 500000
        ]
    }

    df = pd.DataFrame(data)

    result = detect_anomalies(df, contamination=0.1)

    assert len(result) == len(df)
    assert "is_anomaly" in result.columns
    assert "anomaly_score" in result.columns
    assert result["is_anomaly"].dtype == bool

    print("Anomaly Detection test passed!")
    print(result)


if __name__ == "__main__":
    test_anomaly_detection()
