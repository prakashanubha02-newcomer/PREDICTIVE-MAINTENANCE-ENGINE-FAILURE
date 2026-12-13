%%writefile predictive-maintenance-engine-failure/model_building/prep.py
"""
Data Preparation Module
Predictive Maintenance Classification Project

Responsibilities:
1. Load the cleaned dataset.
2. Separate predictor variables and target.
3. Validate the dataset.
4. Perform stratified train-test splitting.
5. Save reusable datasets for downstream ML jobs.
6. Save split metadata for reproducibility.
"""
# for data manipulation
import pandas as pd
import json
from pathlib import Path
# for data preprocessing and pipeline creation
from sklearn.model_selection import train_test_split
# --------------------------------------------------
# 1. DEFINE PROJECT PATHS
# --------------------------------------------------

DATA_PATH = Path("predictive-maintenance-engine-failure/data/engine_data.csv")
OUTPUT_DIR = Path("predictive-maintenance-engine-failure/data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
# --------------------------------------------------
# 2. LOAD CLEANED DATASET
# --------------------------------------------------
df = pd.read_csv(DATA_PATH)
# Remove accidental whitespace in column names
df.columns = df.columns.str.strip()
print("Dataset loaded successfully.")
print("Dataset shape:", df.shape)
# --------------------------------------------------
# 3. DEFINE TARGET AND PREDICTOR VARIABLES
# --------------------------------------------------
target = "Engine Condition"
numeric_features = [
    "Engine rpm",
    "Lub oil pressure",
    "Fuel pressure",
    "Coolant pressure",
    "lub oil temp",
    "Coolant temp"
]

# Check whether all required columns exist
required_columns = numeric_features + [target]
missing_columns = [
    col for col in required_columns
    if col not in df.columns
]
if missing_columns:
    raise ValueError(
        f"Required columns missing: {missing_columns}"
    )
# --------------------------------------------------
# 4. DATA VALIDATION
# --------------------------------------------------
# Check missing values in selected columns
missing_values = df[required_columns].isnull().sum()
if missing_values.sum() > 0:
    raise ValueError(
        "Missing values detected. Resolve them "
        "before proceeding with the split:\n"
        f"{missing_values[missing_values > 0]}"
    )
# Check target classes
if df[target].nunique() != 2:
    raise ValueError(
        "Expected a binary classification target."
    )

if not set(df[target].unique()).issubset({0, 1}):
    raise ValueError(
        "Engine Condition must contain binary labels 0 and 1."
    )

# Confirm predictor data is numeric
if not all(
    pd.api.types.is_numeric_dtype(df[col])
    for col in numeric_features
):
    raise TypeError("All selected predictors must be numeric.")

print("\nData validation completed.")
print("\nTarget class distribution:")
print(df[target].value_counts(normalize=True))
# --------------------------------------------------
# 5. DEFINE X AND y
# --------------------------------------------------
X = df[numeric_features].copy()
y = df[target].copy()
print("\nPredictor shape:", X.shape)
print("Target shape:", y.shape)
# --------------------------------------------------
# 6. STRATIFIED TRAIN-TEST SPLIT
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
print("\nTrain-Test split completed.")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)
# --------------------------------------------------
# 7. SAVE FOUR REUSABLE DATA ARTIFACTS
# --------------------------------------------------
X_train.to_csv(
    OUTPUT_DIR / "X_train.csv", index=False
)

X_test.to_csv(
    OUTPUT_DIR / "X_test.csv", index=False
)

y_train.to_frame(name=target).to_csv(
    OUTPUT_DIR / "y_train.csv", index=False
)

y_test.to_frame(name=target).to_csv(
    OUTPUT_DIR / "y_test.csv", index=False
)
# --------------------------------------------------
# 8. SAVE SPLIT METADATA
# --------------------------------------------------
metadata = {
    "project": "Predictive Maintenance",
    "target": target,
    "features": numeric_features,
    "split_strategy": "Stratified Train-Test Split",
    "train_ratio": 0.80,
    "test_ratio": 0.20,
    "random_state": 42,
    "total_records": int(len(df)),
    "train_records": int(len(X_train)),
    "test_records": int(len(X_test)),
    "train_class_distribution": {
        str(k): round(float(v), 4)
        for k, v in y_train.value_counts(
            normalize=True
        ).items()
    },
    "test_class_distribution": {
        str(k): round(float(v), 4)
        for k, v in y_test.value_counts(
            normalize=True
        ).items()
    }
}
with open(
    OUTPUT_DIR / "split_metadata.json", "w"
) as f:
    json.dump(metadata, f, indent=4)
# --------------------------------------------------
# 9. FINAL CONFIRMATION
# --------------------------------------------------
print("\nData preparation completed successfully.")

print("\nGenerated artifacts:")
for file in sorted(OUTPUT_DIR.iterdir()):
    print("-", file)
print("\nAll datasets are ready for the next ML job.")
