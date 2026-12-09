
import pandas as pd

from src.cleaning.data_cleaner import clean_dataset


def test_clean_dataset():

    data = {
        "Name": ["Amit", "Rahul", "Neel", "Neel"],
        "Age": [21, None, 23, 23],
        "Department": ["IT", "HR", None, None],
        "Salary": [30000, 40000, 50000, 50000]
    }

    df = pd.DataFrame(data)

    cleaned_df, report = clean_dataset(df)

    # Check cleaning results
    assert len(cleaned_df) == 3
    assert cleaned_df.isnull().sum().sum() == 0

    assert report["duplicates_removed"] == 1
    assert report["missing_values_filled"] == 2

    # Check original dataset remains unchanged
    assert df.isnull().sum().sum() == 3
    assert len(df) == 4

    print("Data Cleaner test passed!")
    print("\nCleaning Report:")
    print(report)

    print("\nCleaned Dataset:")
    print(cleaned_df)


if __name__ == "__main__":
    test_clean_dataset()
