
from src.ingestion.data_loader import load_dataset
from src.analysis.data_profiler import profile_dataset


def test_pipeline():

    # Step 1: Load dataset
    df = load_dataset("data/raw/employees.csv")

    # Step 2: Profile dataset
    profile = profile_dataset(df)

    # Step 3: Display results
    print("\n========== TABLIFY REPORT ==========")

    print("Total Rows:", profile["total_rows"])
    print("Total Columns:", profile["total_columns"])
    print("Missing Cells:", profile["missing_cells"])
    print("Duplicate Rows:", profile["duplicate_rows"])
    print("Memory Usage:", profile["memory_usage_mb"], "MB")

    print("\n========== COLUMN DETAILS ==========")

    for column, details in profile["columns"].items():
        print(f"\nColumn: {column}")
        print("Data Type:", details["data_type"])
        print("Unique Values:", details["unique_values"])
        print("Missing Values:", details["missing_values"])

    print("\nTablify pipeline executed successfully!")


if __name__ == "__main__":
    test_pipeline()
