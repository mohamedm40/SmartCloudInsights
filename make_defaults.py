import os
import json
import pandas as pd

DATA_PATH = os.path.join("data", "student.csv")
OUT_PATH = os.path.join("models", "feature_defaults.json")

os.makedirs("models", exist_ok=True)

df = pd.read_csv(DATA_PATH, sep=";")

X = df.drop(columns=["G3"])

defaults = {}

for col in X.columns:
    if X[col].dtype == "object":
        defaults[col] = X[col].mode(dropna=True).iloc[0]
    else:
        s = pd.to_numeric(X[col], errors="coerce")
        defaults[col] = float(s.median())

with open(OUT_PATH, "w", encoding="utf-8") as f:
    json.dump(defaults, f, indent=2)

print("Saved defaults to:", OUT_PATH)
print("Total columns:", len(defaults))
