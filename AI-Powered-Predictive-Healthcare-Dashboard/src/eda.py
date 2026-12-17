
import pandas as pd
from pathlib import Path

# Locate project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Load dataset
DATA_PATH = PROJECT_ROOT / "dataset" / "heart_disease_raw.csv"

df = pd.read_csv(DATA_PATH)

# Basic dataset inspection
print("\n========== DATASET OVERVIEW ==========")

print("\nShape:")
print(df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("\nLast 5 Records:")
print(df.tail())

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe(include="all").T)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())