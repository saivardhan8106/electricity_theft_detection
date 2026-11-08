from pathlib import Path
import hashlib
import numpy as np
import pandas as pd


DATA_PATH = Path("data/raw/sgcc.csv")
OUTPUT_PATH = Path("results/metrics/sgcc_audit.txt")

EXPECTED_START = pd.Timestamp("2014-01-01")
EXPECTED_END = pd.Timestamp("2016-10-31")


# Calculate the SHA-256 cyptographic hash of the file at the given path
# This is used to verify the integrity of the dataset
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# Check the integrity and structure of the SGCC dataset, reporting on various metrics
def main():
    
    # File Verification and Loading
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH.resolve()}\n"
            "Place the dataset in data/raw/ or update DATA_PATH."
        )

    df = pd.read_csv(DATA_PATH, dtype={"CONS_NO": "string", "FLAG": "string"}, low_memory=False,)
    
    # Reporting Utility
    lines = []
    def report(message=""):
        print(message)
        lines.append(str(message))
        
    # Metadata Collection
    report("=== SGCC DATASET AUDIT ===")
    report(f"File: {DATA_PATH}")
    report(f"SHA-256: {sha256_file(DATA_PATH)}")
    report(f"Rows: {len(df):,}")
    report(f"Columns: {len(df.columns):,}")
    report(f"Duplicate full rows: {df.duplicated().sum():,}")
    report(f"Column names: {df.columns.tolist()}")
    
    # Column Cleanup
    df.columns = df.columns.astype(str).str.strip()
    
    # Schema Validation
    required = {"CONS_NO", "FLAG"}
    missing_columns = required - set(df.columns)
    if missing_columns:
        raise ValueError(f"Required columns missing: {sorted(missing_columns)}")
        
    # Date Column Validation and Analysis
    date_columns = []
    invalid_date_columns = []

    for column in df.columns:
        if column in required:
            continue

        parsed = pd.to_datetime(column, errors="coerce", dayfirst=False,)

        if pd.notna(parsed):
            date_columns.append((column, parsed))
        else:
            invalid_date_columns.append(column)

    date_columns.sort(key=lambda item: item[1])

    report(f"Recognized date columns: {len(date_columns):,}")
    report(f"Other non-date columns: {invalid_date_columns}")

    if date_columns:
        first_date = date_columns[0][1]
        last_date = date_columns[-1][1]

        report(f"First date column: {first_date.date()}")
        report(f"Last date column: {last_date.date()}")

        expected_days = (EXPECTED_END - EXPECTED_START).days + 1

        report(f"Expected daily dates: {expected_days}")
        report(
            "Date count matches expected period: "
            f"{len(date_columns) == expected_days}"
        )

        expected_dates = pd.date_range(EXPECTED_START, EXPECTED_END, freq="D")
        actual_dates = {date for _, date in date_columns}
        missing_dates = [
            date for date in expected_dates
            if date not in actual_dates
        ]

        report(f"Missing dates in expected period: {len(missing_dates)}")

        if missing_dates:
            report("First missing dates: " + ", ".join(str(date.date()) for date in missing_dates[:10]))
            
    # Consumer ID and Label Checks
    consumer_ids = df["CONS_NO"].str.strip()
    report(f"Missing consumer IDs: {consumer_ids.isna().sum():,}")
    report(
        "Blank consumer IDs: "
        f"{consumer_ids.eq('').fillna(False).sum():,}"
    )
    report(
        "Consumers with repeated CONS_NO: "
        f"{consumer_ids.duplicated(keep=False).sum():,} rows"
    )

    labels = df["FLAG"].str.strip()
    report(f"FLAG values including missing: {labels.value_counts(dropna=False).to_dict()}")
    
    # Consumption Data Quality Audit
    if date_columns:
        date_names = [name for name, _ in date_columns]
        consumption = df[date_names].apply(
            pd.to_numeric, errors="coerce"
        )

        report(
            f"Missing/non-numeric consumption cells: "
            f"{int(consumption.isna().sum().sum()):,}"
        )
        report(
            f"Negative consumption cells: "
            f"{int((consumption < 0).sum().sum()):,}"
        )
        report(
            f"Zero consumption cells: "
            f"{int((consumption == 0).sum().sum()):,}"
        )

        report(
            "Consumers with all values missing: "
            f"{int(consumption.isna().all(axis=1).sum()):,}"
        )
        report(
            "Consumers with constant non-missing consumption: "
            f"{int((consumption.nunique(axis=1, dropna=True) <= 1).sum()):,}"
        )

        report("\nConsumption summary:")
        report(consumption.describe().to_string())

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text("\n".join(lines), encoding="utf-8")

    report(f"\nAudit report saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
