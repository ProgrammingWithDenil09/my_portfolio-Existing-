
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from joblib import dump

ROOT = Path(__file__).resolve().parents[1]

# 1. Load original data
df = pd.read_csv(
    ROOT / "dataset" / "heart_disease_raw.csv"
)

# 2. Remove records with missing target labels
df = df.dropna(subset=["num"]).copy()

# 3. Convert original target to binary
df["num"] = pd.to_numeric(df["num"])

y = (df["num"] > 0).astype(int)

# 4. Separate input features
X = df.drop(columns=["num"])

# Explicitly identify categorical features
categorical_features = [
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
    "ca",
    "thal"
]

# Remaining columns are numerical
numerical_features = [
    col for col in X.columns
    if col not in categorical_features
]

# 5. Numerical preprocessing
numerical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# 6. Categorical preprocessing
categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# 7. Combine preprocessing pipelines
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ]
)

# 8. Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 9. Fit only on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Transform testing data using training-fitted preprocessing
X_test_processed = preprocessor.transform(X_test)

# 10. Save preprocessor
MODEL_DIR = ROOT / "model"
MODEL_DIR.mkdir(exist_ok=True)

dump(
    preprocessor,
    MODEL_DIR / "preprocessor.joblib"
)

# 11. Display results
print("\n========== PREPROCESSING RESULTS ==========")

print("Original data:", df.shape)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

print("Processed training shape:", X_train_processed.shape)
print("Processed testing shape:", X_test_processed.shape)

print("\nTarget distribution:")
print(y.value_counts())

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

print("\nPreprocessing completed successfully!")