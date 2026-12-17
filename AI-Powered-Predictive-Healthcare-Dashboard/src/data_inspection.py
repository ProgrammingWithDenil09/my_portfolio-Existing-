
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

file_path = ROOT / "dataset" / "heart_disease_raw.csv"

df = pd.read_csv(file_path)

print("Total Records:", len(df))
print("Total Columns:", len(df.columns))

print("\nStatistical Summary:")
print(df.describe())

print("\nUnique Values:")
for column in df.columns:
    print(column, ":", df[column].nunique())