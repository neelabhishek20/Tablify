
import pandas as pd

from src.analysis.eda import generate_eda_report


def test_eda():

    data = {
        "Name": ["Amit", "Rahul", "Neel", "Priya", "Karan"],
        "Age": [21, 22, 21, 23, 22],
        "Department": ["IT", "HR", "IT", "Finance", "IT"],
        "Salary": [35000, 40000, 45000, 50000, 35000]
    }

    df = pd.DataFrame(data)

    report = generate_eda_report(df)

    # Verify dataset dimensions
    assert report["dataset_shape"]["rows"] == 5
    assert report["dataset_shape"]["columns"] == 4

    # Verify numerical analysis
    assert "Salary" in report["numerical_summary"]
    assert "Age" in report["correlation"]

    # Verify categorical analysis
    assert "Department" in report["categorical_summary"]

    print("EDA test passed!")

    print("\nNumerical Summary:")
    print(report["numerical_summary"])

    print("\nCategorical Summary:")
    print(report["categorical_summary"])

    print("\nCorrelation:")
    print(report["correlation"])


if __name__ == "__main__":
    test_eda()
