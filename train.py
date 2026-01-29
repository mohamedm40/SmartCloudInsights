import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score
)

DATA_PATH = os.path.join("data", "student.csv")
MODELS_DIR = "models"
SCREENSHOTS_DIR = "screenshots"

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(SCREENSHOTS_DIR, exist_ok=True)

print("Loading dataset:", DATA_PATH)

df = pd.read_csv(DATA_PATH, sep=";")

df["at_risk"] = (df["G3"] < 10).astype(int)

X = df.drop(columns=["G3", "at_risk"])
y = df["at_risk"]

cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
num_cols = [c for c in X.columns if c not in cat_cols]

print(f"Rows: {len(df)}, Categorical cols: {len(cat_cols)}, Numeric cols: {len(num_cols)}")
print("Target distribution (0=not at-risk, 1=at-risk):")
print(y.value_counts(normalize=True).round(3))

# Preprocess
preprocess = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ]
)

# Model
model = LogisticRegression(max_iter=2000)

pipeline = Pipeline(steps=[
    ("preprocess", preprocess),
    ("model", model)
])

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train
print("\nTraining model...")
pipeline.fit(X_train, y_train)

# Predict
y_pred = pipeline.predict(X_test)

y_proba = pipeline.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, y_proba)

print("\n=== RESULTS (Logistic Regression) ===")
print("ROC-AUC:", round(auc, 4))
print(classification_report(y_test, y_pred, digits=4))

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Not Risk", "At Risk"])
disp.plot(values_format="d")
plt.title("Confusion Matrix - Student At-Risk Prediction")
cm_path = os.path.join(SCREENSHOTS_DIR, "confusion_matrix.png")
plt.savefig(cm_path, dpi=200, bbox_inches="tight")
plt.close()

print("Saved confusion matrix to:", cm_path)

# Save model
model_path = os.path.join(MODELS_DIR, "student_risk_model.joblib")
joblib.dump(pipeline, model_path)
print("Saved trained model to:", model_path)
