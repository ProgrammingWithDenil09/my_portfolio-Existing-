
import pandas as pd

from pathlib import Path
from joblib import load

from sklearn.model_selection import train_test_split

# 1. Project paths

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "dataset" / "heart_disease_raw.csv"
MODEL_PATH = ROOT / "model" / "best_model.joblib"

# 2. Load dataset

df = pd.read_csv(DATA_PATH)

df = df.dropna(subset=["num"]).copy()
df["num"] = pd.to_numeric(df["num"])

X = df.drop(columns=["num"])
y = (df["num"] > 0).astype(int)

# 3. Recreate test dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 4. Load trained pipeline

model = load(MODEL_PATH)

# 5. Select one test record

patient = X_test.iloc[[0]]

actual_value = y_test.iloc[0]

prediction = model.predict(patient)[0]

probability = model.predict_proba(patient)[0][1]

# 6. Display patient information

print("\n========== PATIENT INPUT INFORMATION ==========")

print(patient.T.to_string())

# 7. Display prediction

print("\n========== MODEL PREDICTION ==========")

if prediction == 1:
    print("Model output: Disease recorded (Class 1)")
else:
    print("Model output: No disease recorded (Class 0)")

print(
    f"Model-estimated probability for Class 1: "
    f"{probability * 100:.2f}%"
)

print(
    f"Model-estimated probability for Class 0: "
    f"{(1 - probability) * 100:.2f}%"
)

# 8. Compare with actual test label

print("\n========== TEST RECORD COMPARISON ==========")

print("Actual dataset label:", actual_value)
print("Predicted label:", prediction)

if actual_value == prediction:
    print("Prediction matches the recorded test label.")
else:
    print("Prediction differs from the recorded test label.")

# 9. Responsible interpretation

print("\n========== IMPORTANT NOTICE ==========")

print(
    "This is an educational machine learning prediction, "
    "not a medical diagnosis."
)

print(
    "The probability is a model output and should not be "
    "interpreted as a clinically validated risk estimate."
)

print(
    "Feature importance describes overall model behavior, "
    "not individual medical causation."
)

print("\nIndividual prediction analysis completed!")