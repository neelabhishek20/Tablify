
from src.ingestion.data_loader import load_dataset


def test_load_dataset():

    file_path = "data/raw/employees.csv"

    df = load_dataset(file_path)

    assert len(df) == 5
    assert len(df.columns) == 4

    print("Data Loader test passed!")
    print(df)


if __name__ == "__main__":
    test_load_dataset()
