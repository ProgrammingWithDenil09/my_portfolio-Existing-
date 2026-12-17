
import pandas as pd
from pathlib import Path
from ucimlrepo import fetch_ucirepo

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Dataset storage location
DATASET_DIR = PROJECT_ROOT / "dataset"
DATASET_DIR.mkdir(exist_ok=True)

# Step 1: Fetch the UCI dataset
print("Connecting to UCI Repository...")

heart_disease = fetch_ucirepo(id=45)

# Step 2: Extract features and target
X = heart_disease.data.features
y = heart_disease.data.targets

# Step 3: Combine features and target
df = pd.concat([X, y], axis=1)

# Step 4: Save original dataset
output_path = DATASET_DIR / "heart_disease_raw.csv"

df.to_csv(output_path, index=False)

# Step 5: Display dataset information
print("\nDataset downloaded successfully!")

print("\nDataset Shape:")
print(df.shape)

print("\nFirst Five Records:")
print(df.head())

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nTarget Distribution:")
print(df["num"].value_counts(dropna=False).sort_index())

print("\nSaved File:")
print(output_path)