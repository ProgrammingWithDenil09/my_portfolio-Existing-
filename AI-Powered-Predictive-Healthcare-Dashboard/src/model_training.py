
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from joblib import dump
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(ROOT / "dataset" / "heart_disease_raw.csv")
df = df.dropna(subset=["num"]).copy()
df["num"] = pd.to_numeric(df["num"])

X = df.drop(columns=["num"])
y = (df["num"] > 0).astype(int)

# --------------------------------------------------
# 2. IDENTIFY FEATURES
# --------------------------------------------------

categorical_features = [
    "sex", "cp", "fbs", "restecg",
    "exang", "slope", "ca", "thal"
]

numerical_features = [
    col for col in X.columns
    if col not in categorical_features
]

# --------------------------------------------------
# 3. CREATE PREPROCESSING PIPELINE
# --------------------------------------------------

numerical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])

# --------------------------------------------------
# 4. TRAIN / TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# --------------------------------------------------
# 5. DEFINE MODELS
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )
}

# --------------------------------------------------
# 6. CROSS-VALIDATION ON TRAINING DATA
# --------------------------------------------------

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}

cv_results = []

print("\n========== CROSS-VALIDATION RESULTS ==========")

for name, classifier in models.items():

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=5,
        scoring=scoring,
        n_jobs=-1
    )

    result = {"Model": name}

    for metric in scoring:
        mean_score = scores[f"test_{metric}"].mean()
        std_score = scores[f"test_{metric}"].std()

        result[f"{metric}_mean"] = mean_score
        result[f"{metric}_std"] = std_score

    cv_results.append(result)

    print(f"\n{name}")
    for metric in scoring:
        print(
            f"{metric}: "
            f"{result[f'{metric}_mean']:.3f} "
            f"+/- {result[f'{metric}_std']:.3f}"
        )

# --------------------------------------------------
# 7. SELECT MODEL USING CV RECALL
# --------------------------------------------------

results_df = pd.DataFrame(cv_results)

# Recall is used as the selection metric for this
# educational screening-oriented comparison.
best_index = results_df["recall_mean"].idxmax()
best_model_name = results_df.loc[best_index, "Model"]

print("\nSelected model based on mean CV recall:")
print(best_model_name)

# --------------------------------------------------
# 8. TRAIN SELECTED MODEL ON FULL TRAINING DATA
# --------------------------------------------------

best_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", models[best_model_name])
])

best_pipeline.fit(X_train, y_train)

# --------------------------------------------------
# 9. FINAL HELD-OUT TEST EVALUATION
# --------------------------------------------------

y_pred = best_pipeline.predict(X_test)
y_probability = best_pipeline.predict_proba(X_test)[:, 1]

print("\n========== FINAL TEST RESULTS ==========")

print("Accuracy:", round(accuracy_score(y_test, y_pred), 3))
print("Precision:", round(precision_score(y_test, y_pred, zero_division=0), 3))
print("Recall:", round(recall_score(y_test, y_pred, zero_division=0), 3))
print("F1 Score:", round(f1_score(y_test, y_pred, zero_division=0), 3))
print("ROC-AUC:", round(roc_auc_score(y_test, y_probability), 3))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# --------------------------------------------------
# 10. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(y_test, y_pred)

OUTPUT_DIR = ROOT / "screenshots"
OUTPUT_DIR.mkdir(exist_ok=True)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No disease recorded", "Disease recorded"],
    yticklabels=["No disease recorded", "Disease recorded"]
)

plt.title(f"Confusion Matrix - {best_model_name}")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix.png")
plt.show()

# --------------------------------------------------
# 11. SAVE MODEL AND RESULTS
# --------------------------------------------------

MODEL_DIR = ROOT / "model"
MODEL_DIR.mkdir(exist_ok=True)

dump(best_pipeline, MODEL_DIR / "best_model.joblib")

results_df.to_csv(
    MODEL_DIR / "model_comparison.csv",
    index=False
)

print("\nSaved model:", MODEL_DIR / "best_model.joblib")
print("Saved comparison:", MODEL_DIR / "model_comparison.csv")
print("Saved confusion matrix:", OUTPUT_DIR / "confusion_matrix.png")

print("\nModel development completed successfully!")