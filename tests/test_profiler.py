
import pandas as pd

from src.analysis.data_profiler import profile_dataset


def test_profile_dataset():

    # Create a sample dataset
    data = {
        "Name": ["Amit", "Rahul", "Neel", "Neel"],
        "Age": [21, 22, None, None],
        "Salary": [30000, 40000, 50000, 50000]
    }

    df = pd.DataFrame(data)

    # Generate dataset profile
    result = profile_dataset(df)

    # Verify results
    assert result["total_rows"] == 4
    assert result["total_columns"] == 3
    assert result["missing_cells"] == 2
    assert result["duplicate_rows"] == 1

    print("All profiler tests passed!")


if __name__ == "__main__":
    test_profile_dataset()
