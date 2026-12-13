%%writefile predictive-maintenance-engine-failure/data/data_register.py
import pandas as pd
from pathlib import Path

# Locate dataset in the same folder as this script
DATA_PATH = Path(__file__).resolve().parent / "engine_data.csv"

# Step 1: Check dataset availability
if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

# Step 2: Load raw dataset
df = pd.read_csv(DATA_PATH)

# Step 3: Validate dataset is not empty
if df.empty:
    raise ValueError("Dataset is empty.")

# Step 4: Validate expected columns
expected_columns = [
    'Engine rpm',
    'Lub oil pressure',
    'Fuel pressure',
    'Coolant pressure',
    'lub oil temp',
    'Coolant temp',
    'Engine Condition'
]

missing = [c for c in expected_columns if c not in df.columns]

if missing:
    raise ValueError(f"Missing expected columns: {missing}")

# Step 5: Check duplicate column names
if df.columns.duplicated().any():
    raise ValueError("Duplicate column names detected.")

# Step 6: Validate numeric columns
numeric_columns = [
    'Engine rpm',
    'Lub oil pressure',
    'Fuel pressure',
    'Coolant pressure',
    'lub oil temp',
    'Coolant temp'
]

non_numeric = [
    c for c in numeric_columns
    if not pd.api.types.is_numeric_dtype(df[c])
]

if non_numeric:
    raise ValueError(f"Non-numeric columns detected: {non_numeric}")

# Step 7: Validate target column
target = 'Engine Condition'

if df[target].isnull().any():
    raise ValueError("Target column contains missing values.")

invalid_labels = set(df[target].unique()) - {0, 1}

if invalid_labels:
    raise ValueError(f"Invalid target labels: {invalid_labels}")

# Step 8: Print registration summary
print("DATASET REGISTERED AND VALIDATED SUCCESSFULLY")
print("-" * 50)

print(f"Dataset path: {DATA_PATH}")
print(f"Rows: {df.shape[0]}")
print(f"Columns: {df.shape[1]}")

print("\nColumn names:")
print(list(df.columns))

print("\nMissing values:")
print(df.isnull().sum())

print(f"\nDuplicate records: {df.duplicated().sum()}")

print("\nTarget distribution:")
print(df[target].value_counts().sort_index())

print("\nTarget percentage:")
print(df[target].value_counts(normalize=True).mul(100).round(2))
