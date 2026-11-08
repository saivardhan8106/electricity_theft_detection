from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler


# Configuration
DATA_PATH = Path("data/raw/sgcc.csv")
OUTPUT_DIR = Path("data/processed")
REPORT_PATH = Path("results/metrics/preprocessing_report.json")

CSV_ENCODING = "utf-8-sig"

START_DATE = pd.Timestamp("2014-01-01")
END_DATE = pd.Timestamp("2016-10-31")

RANDOM_STATE = 42
TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15

ID_COLUMN = "CONS_NO"
TARGET_COLUMN = "FLAG"


# Parsing the Date Columns in the dataset using the expected MM/DD/YYYY format
def parse_date_column(name):
    return pd.to_datetime(str(name).strip(), format="%m/%d/%Y", errors="coerce",)


# Load, Validate and Standardize the electricity consumption dataset
def load_dataset():
    
    # File Verification and Loading
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH.resolve()}"
        )

    df = pd.read_csv(DATA_PATH, encoding=CSV_ENCODING, dtype={ID_COLUMN: "string", TARGET_COLUMN: "string"}, low_memory=False,)
    
    # Check Column Integrity and Uniqueness
    df.columns = df.columns.astype(str).str.strip()
    if not df.columns.is_unique:
        raise ValueError(
            "Duplicate column names detected. Resolve them before "
            "preprocessing."
        )
    
    # Check whether the CONS_NO, FLAG columns are present in the dataset
    required = {ID_COLUMN, TARGET_COLUMN}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    # Parse date columns using the expected MM/DD/YYYY format
    date_to_column = {}
    non_date_columns = []
    for column in df.columns:
        if column in required:
            continue

        parsed = pd.to_datetime(str(column).strip(), format="%m/%d/%Y", errors="coerce",)

        if pd.isna(parsed):
            non_date_columns.append(column)
            continue

        # Keep only dates in the configured project period
        if START_DATE <= parsed <= END_DATE:
            if parsed in date_to_column:
                raise ValueError(
                    f"Multiple columns represent the same date: "
                    f"{parsed.date()}. Resolve duplicate date columns."
                )

            date_to_column[parsed] = column

    expected_dates = pd.date_range(START_DATE, END_DATE, freq="D")

    missing_dates = [
        date for date in expected_dates
        if date not in date_to_column
    ]

    # Report missing dates, but do not stop the pipeline.
    if missing_dates:
        print(
            f"\nWARNING: {len(missing_dates)} daily date column(s) "
            "are missing from the source dataset."
        )
        print(
            "These dates will be inserted as missing values and "
            "imputed using training data only."
        )
        print(
            "Missing dates:",
            [str(date.date()) for date in missing_dates],
        )

    if non_date_columns:
        print(
            "WARNING: Ignoring unrecognized non-date columns:",
            non_date_columns,
        )

    # Chronological Sequence Alignment
    ordered_columns = []
    for date in expected_dates:
        if date in date_to_column:
            column = date_to_column[date]
        else:
            # Create a column for the absent date
            column = date.strftime("%m/%d/%Y")
            df[column] = np.nan

        ordered_columns.append(column)

    print(f"Expected sequence length: {len(expected_dates)} days")
    print(f"Available source dates: {len(date_to_column)}")
    print(f"Inserted missing dates: {len(missing_dates)}")

    return df, ordered_columns, missing_dates


# End-to-end Preprocessing, Cleaning, Train-Test Splitting, Imputation, Scaling and Serialization Pipeline
def main():
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df, date_columns, missing_dates = load_dataset()
    report = {
        "input_file": str(DATA_PATH),
        "rows_initial": int(len(df)),
        "date_columns": int(len(date_columns)),
        "date_start": str(START_DATE.date()),
        "date_end": str(END_DATE.date()),
        "random_state": RANDOM_STATE,
    }
    
    report["inserted_missing_date_columns"] = [str(date.date()) for date in missing_dates]

    # Ensure that the Consumer IDs are not missing
    df[ID_COLUMN] = df[ID_COLUMN].str.strip()
    df[TARGET_COLUMN] = df[TARGET_COLUMN].str.strip()
    blank_ids = (
        df[ID_COLUMN].isna() | df[ID_COLUMN].eq("")
    )
    if blank_ids.any():
        raise ValueError(
            f"{int(blank_ids.sum())} rows have missing or blank "
            "consumer IDs. Investigate them before proceeding."
        )
    
    # Flag Duplicate IDs
    duplicate_ids = df[ID_COLUMN].duplicated(keep=False)
    if duplicate_ids.any():
        examples = (
            df.loc[duplicate_ids, ID_COLUMN]
            .drop_duplicates()
            .head(10)
            .tolist()
        )
        raise ValueError(
            "Repeated consumer IDs detected. Do not arbitrarily "
            f"delete them. Example IDs: {examples}"
        )

    # Mapping FLAGs to binary labels for model training
    labels = df[TARGET_COLUMN].map({"0": 0, "1": 1})
    if labels.isna().any():
        unexpected = (
            df.loc[labels.isna(), TARGET_COLUMN]
            .value_counts(dropna=False)
            .to_dict()
        )
        raise ValueError(
            f"Missing or unexpected FLAG values: {unexpected}. "
            "Verify the dataset's label encoding."
        )
    y = labels.to_numpy(dtype=np.int64)
    class_counts = {
        str(int(k)): int(v)
        for k, v in pd.Series(y).value_counts().items()
    }
    if len(class_counts) != 2:
        raise ValueError(
            "Both classes are required for this binary "
            "classification pipeline."
        )

    report["class_counts"] = class_counts

    # Coerce invalid numeric strings to NaN for auditing
    X_df = df[date_columns].apply(
        pd.to_numeric, errors="coerce"
    )

    # Initial safety checks for missing, negative, zero, and constant sequences
    report["missing_or_non_numeric_cells_initial"] = int(
        X_df.isna().sum().sum()
    )
    report["negative_cells"] = int((X_df < 0).sum().sum())
    report["zero_cells"] = int((X_df == 0).sum().sum())
    report["rows_all_missing"] = int(X_df.isna().all(axis=1).sum())
    report["constant_nonmissing_sequences"] = int(
        (X_df.nunique(axis=1, dropna=True) <= 1).sum()
    )

   
    # Handle consumers with no usable readings
    all_missing_mask = X_df.isna().all(axis=1)

    # Record the affected consumers for auditability
    excluded_consumer_ids = (
        df.loc[all_missing_mask, ID_COLUMN]
        .astype(str)
        .tolist()
    )
    excluded_count = int(all_missing_mask.sum())
    if excluded_count > 0:
        print(
            f"\nWARNING: Excluding {excluded_count} consumer(s) "
            "with no valid consumption readings."
        )
        print(
            "These consumers cannot provide usable input sequences "
            "for model training or evaluation."
        )
        print(
            "Excluded consumer IDs (first 10):",
            excluded_consumer_ids[:10],
        )

        # Remove only consumers whose entire consumption sequence is missing
        # Preserve all partially observed sequences
        keep_mask = ~all_missing_mask
        df = df.loc[keep_mask].reset_index(drop=True)
        X_df = X_df.loc[keep_mask].reset_index(drop=True)
        y = y[keep_mask.to_numpy()]

    # Record the exclusion in the audit report
    report["consumers_excluded_all_readings_missing"] = excluded_count
    report["excluded_consumer_ids"] = excluded_consumer_ids
    report["rows_after_all_missing_exclusion"] = int(len(df))

    # Recalculate class counts after exclusions
    class_counts = {
        str(int(label)): int(count)
        for label, count in
        pd.Series(y).value_counts().items()
    }
    report["class_counts_after_exclusion"] = class_counts
    if len(y) == 0:
        raise ValueError(
            "No consumers with valid consumption readings remain."
        )
    if len(class_counts) != 2:
        raise ValueError(
            "After excluding consumers with all readings missing, "
            "both FLAG classes are not represented. Review the data "
            "before attempting a stratified split."
        )
    print(f"Consumers remaining: {len(df):,}")
    print(f"Class counts after exclusion: {class_counts}")


    # Handling negative values
    if (X_df < 0).any().any():
        raise ValueError(
            "Negative consumption readings exist. Investigate their "
            "meaning and data quality before continuing. The original "
            "data has not been changed."
        )

    # Splitting the dataset into training, validation, and test sets using stratified sampling
    indices = np.arange(len(df))
    train_idx, temporary_idx = train_test_split(
        indices,
        test_size=TEST_SIZE + VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    relative_test_size = (
        TEST_SIZE / (TEST_SIZE + VALIDATION_SIZE)
    )
    validation_idx, test_idx = train_test_split(
        temporary_idx,
        test_size=relative_test_size,
        random_state=RANDOM_STATE,
        stratify=y[temporary_idx],
    )
    X_train_raw = X_df.iloc[train_idx].copy()
    X_val_raw = X_df.iloc[validation_idx].copy()
    X_test_raw = X_df.iloc[test_idx].copy()

    y_train = y[train_idx]
    y_val = y[validation_idx]
    y_test = y[test_idx]

    # Imputation of missing values using per-date medians from the training set

    # Per-date training medians
    date_medians = X_train_raw.median(axis=0)

    # If a date has no usable training values, use the pooled
    # training readings' median as a fallback
    pooled_training_median = X_train_raw.stack().median()

    if pd.isna(pooled_training_median):
        raise ValueError(
            "No valid training consumption values are available."
        )

    date_medians = date_medians.fillna(pooled_training_median)

    X_train_imputed = X_train_raw.fillna(date_medians)
    X_val_imputed = X_val_raw.fillna(date_medians)
    X_test_imputed = X_test_raw.fillna(date_medians)

    # Robust Scaling
    scaler = RobustScaler()

    # Fit one scaler on the pooled readings of training consumers
    scaler.fit(X_train_imputed.to_numpy().reshape(-1, 1))
    def scale_sequences(frame):
        values = frame.to_numpy(dtype=np.float64)
        scaled = scaler.transform(
            values.reshape(-1, 1)
        ).reshape(values.shape)

        if not np.isfinite(scaled).all():
            raise ValueError(
                "Non-finite values found after preprocessing."
            )

        return scaled.astype(np.float32)

    X_train = scale_sequences(X_train_imputed)
    X_val = scale_sequences(X_val_imputed)
    X_test = scale_sequences(X_test_imputed)

    # Save Processed Data and Metadata
    np.savez_compressed(
        OUTPUT_DIR / "train.npz",
        X=X_train,
        y=y_train,
        consumer_ids=df.iloc[train_idx][ID_COLUMN].to_numpy(dtype=str),
    )
    np.savez_compressed(
        OUTPUT_DIR / "validation.npz",
        X=X_val,
        y=y_val,
        consumer_ids=df.iloc[validation_idx][ID_COLUMN].to_numpy(
            dtype=str
        ),
    )
    np.savez_compressed(
        OUTPUT_DIR / "test.npz",
        X=X_test,
        y=y_test,
        consumer_ids=df.iloc[test_idx][ID_COLUMN].to_numpy(dtype=str),
    )

    # Save preprocessing parameters and metadata for reproducibility
    preprocessing_metadata = {
        "date_columns": date_columns,
        "training_date_medians": {
            str(k): float(v) for k, v in date_medians.items()
        },
        "pooled_training_median": float(pooled_training_median),
        "robust_scaler_center": float(scaler.center_[0]),
        "robust_scaler_scale": float(scaler.scale_[0]),
        "random_state": RANDOM_STATE,
        "train_fraction": float(len(train_idx) / len(df)),
        "validation_fraction": float(len(validation_idx) / len(df)),
        "test_fraction": float(len(test_idx) / len(df)),
        "scaling_method": "pooled training-only RobustScaler",
    }

    with (OUTPUT_DIR / "preprocessing_metadata.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(preprocessing_metadata, file, indent=2)

    report["rows_after_validation"] = int(len(df))
    report["train_rows"] = int(len(train_idx))
    report["validation_rows"] = int(len(validation_idx))
    report["test_rows"] = int(len(test_idx))
    report["train_shape"] = list(X_train.shape)
    report["validation_shape"] = list(X_val.shape)
    report["test_shape"] = list(X_test.shape)
    report["missing_train_after_imputation"] = int(
        np.isnan(X_train).sum()
    )
    report["missing_validation_after_imputation"] = int(
        np.isnan(X_val).sum()
    )
    report["missing_test_after_imputation"] = int(
        np.isnan(X_test).sum()
    )

    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print("\nPreprocessing completed.")
    print("Training shape:", X_train.shape)
    print("Validation shape:", X_val.shape)
    print("Test shape:", X_test.shape)
    print("Class counts:", class_counts)
    print("Saved arrays to:", OUTPUT_DIR.resolve())
    print("Saved report to:", REPORT_PATH.resolve())


if __name__ == "__main__":
    main()
