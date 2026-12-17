
import pandas as pd

from pathlib import Path
from joblib import load

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "model" / "best_model.joblib"

IMPORTANCE_PATH = ROOT / "model" / "permutation_importance.csv"

# --------------------------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------------------------

def load_trained_model():

    model = load(MODEL_PATH)

    return model

# --------------------------------------------------
# 3. GET FEATURE IMPORTANCE
# --------------------------------------------------

def get_feature_importance():

    importance = pd.read_csv(IMPORTANCE_PATH)

    return importance

# --------------------------------------------------
# 4. GENERATE INDIVIDUAL PREDICTION
# --------------------------------------------------

def predict_patient(patient_data):

    model = load_trained_model()

    # Convert input into DataFrame
    patient = pd.DataFrame([patient_data])

    # Validate input features
    expected_features = list(model.feature_names_in_)

    missing_features = [
        feature for feature in expected_features
        if feature not in patient.columns
    ]

    extra_features = [
        feature for feature in patient.columns
        if feature not in expected_features
    ]

    if missing_features or extra_features:
        raise ValueError(
            f"Missing features: {missing_features}; "
            f"Unexpected features: {extra_features}"
        )

    # Maintain original training feature order
    patient = patient[expected_features]

    # Generate prediction
    prediction = int(model.predict(patient)[0])

    probabilities = model.predict_proba(patient)[0]

    class_probabilities = {
        int(class_label): float(probability)
        for class_label, probability
        in zip(model.classes_, probabilities)
    }

    # Prepare result
    result = {
        "prediction": prediction,
        "class_0_probability": class_probabilities.get(0, 0.0),
        "class_1_probability": class_probabilities.get(1, 0.0),
        "input_features": patient.iloc[0].to_dict(),
        "notice": (
            "Educational model output only. "
            "Not a medical diagnosis."
        )
    }

    return result

# --------------------------------------------------
# 5. TEST SERVICE
# --------------------------------------------------

if __name__ == "__main__":

    model = load_trained_model()

    print("Model loaded successfully!")

    print("\nExpected input features:")

    print(list(model.feature_names_in_))

    importance = get_feature_importance()

    print("\nTop 5 globally important features:")

    print(
        importance.head(5).to_string(index=False)
    )

    print("\nPrediction service is ready!")