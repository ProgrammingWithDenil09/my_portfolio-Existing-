
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    ROOT / "dataset" / "heart_disease_raw.csv"
)

# Create visualization output directory
OUTPUT_DIR = ROOT / "screenshots"
OUTPUT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

# 1. Age distribution
plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="age",
    bins=20,
    kde=True
)

plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")

plt.savefig(OUTPUT_DIR / "age_distribution.png")
plt.show()

# 2. Target distribution
plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="num"
)

plt.title("Heart Disease Target Distribution")
plt.xlabel("Original Target Class")
plt.ylabel("Number of Records")

plt.savefig(OUTPUT_DIR / "target_distribution.png")
plt.show()

# 3. Cholesterol distribution
plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="chol",
    kde=True
)

plt.title("Cholesterol Distribution")

plt.savefig(OUTPUT_DIR / "cholesterol_distribution.png")
plt.show()

# 4. Correlation heatmap
plt.figure(figsize=(12, 9))

correlation = df.corr(numeric_only=True)

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")

plt.savefig(OUTPUT_DIR / "correlation_heatmap.png")
plt.show()

print("Visualizations generated successfully!")