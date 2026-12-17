
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from joblib import load

from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "dataset" / "heart_disease_raw.csv"
MODEL_PATH = ROOT / "model" / "best_model.joblib"

OUTPUT_DIR = ROOT / "model"
SCREENSHOT_DIR = ROOT / "screenshots"

OUTPUT_DIR.mkdir(exist_ok=True)
SCREENSHOT_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

df = df.dropna(subset=["num"]).copy()
df["num"] = pd.to_numeric(df["num"])

X = df.drop(columns=["num"])
y = (df["num"] > 0).astype(int)

print("\nDataset loaded successfully!")
print("Total records:", len(df))
print("Total features:", X.shape[1])


# --------------------------------------------------
# 3. RECREATE TRAIN / TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# --------------------------------------------------
# 4. LOAD TRAINED MODEL
# --------------------------------------------------

model = load(MODEL_PATH)

print("\nTrained model loaded successfully!")


# --------------------------------------------------
# 5. CALCULATE PERMUTATION IMPORTANCE
# --------------------------------------------------

print("\nCalculating permutation importance...")

result = permutation_importance(
    model,
    X_test,
    y_test,
    n_repeats=20,
    random_state=42,
    scoring="recall",
    n_jobs=-1
)


# --------------------------------------------------
# 6. CREATE FEATURE IMPORTANCE TABLE
# --------------------------------------------------

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance_Mean": result.importances_mean,
    "Importance_Std": result.importances_std
})

importance_df = importance_df.sort_values(
    by="Importance_Mean",
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ==========")

print(importance_df.to_string(index=False))


# --------------------------------------------------
# 7. SAVE RESULTS
# --------------------------------------------------

csv_path = OUTPUT_DIR / "permutation_importance.csv"

importance_df.to_csv(
    csv_path,
    index=False
)

print("\nFeature importance saved:", csv_path)


# --------------------------------------------------
# 8. VISUALIZE FEATURE IMPORTANCE
# --------------------------------------------------

plot_df = importance_df.sort_values(
    by="Importance_Mean",
    ascending=True
)

plt.figure(figsize=(10, 7))

plt.barh(
    plot_df["Feature"],
    plot_df["Importance_Mean"],
    xerr=plot_df["Importance_Std"],
    capsize=3
)

plt.axvline(0, linestyle="--", linewidth=1)

plt.title("Permutation Feature Importance")
plt.xlabel("Decrease in Recall After Shuffling")
plt.ylabel("Healthcare Features")

plt.tight_layout()

plot_path = SCREENSHOT_DIR / "permutation_importance.png"

plt.savefig(plot_path, dpi=300)
plt.show()

print("\nVisualization saved:", plot_path)

print("\nModel explainability analysis completed!")
