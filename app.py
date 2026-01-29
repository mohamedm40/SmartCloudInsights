import os
import json
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Any, Dict
from fastapi.middleware.cors import CORSMiddleware

MODEL_PATH = os.path.join("models", "student_risk_model.joblib")
DEFAULTS_PATH = os.path.join("models", "feature_defaults.json")  # <- your generated file name
RESOURCES_PATH = "resources.json"

app = FastAPI(title="SmartCloud Insights API", version="0.1")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model + defaults + resources
if not os.path.exists(MODEL_PATH):
    raise RuntimeError(f"Model not found: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)

if not os.path.exists(DEFAULTS_PATH):
    raise RuntimeError(f"Defaults not found: {DEFAULTS_PATH}")

with open(DEFAULTS_PATH, "r", encoding="utf-8") as f:
    DEFAULTS = json.load(f)

with open(RESOURCES_PATH, "r", encoding="utf-8") as f:
    RESOURCES = json.load(f)

FEATURE_COLUMNS = list(DEFAULTS.keys())

class PredictRequest(BaseModel):
    features: Dict[str, Any] = Field(default_factory=dict)

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True}

@app.post("/predict")
def predict(req: PredictRequest):
    unknown = [k for k in req.features.keys() if k not in FEATURE_COLUMNS]
    if unknown:
        raise HTTPException(status_code=400, detail=f"Unknown feature(s): {unknown}")

    row = DEFAULTS.copy()
    row.update(req.features)

    X = pd.DataFrame([row], columns=FEATURE_COLUMNS)

    proba = float(model.predict_proba(X)[:, 1][0])  # at-risk probability

    if proba < 0.33:
        level = "low"
    elif proba < 0.66:
        level = "medium"
    else:
        level = "high"

    return {
        "at_risk_probability": round(proba, 4),
        "risk_level": level,
        "recommended_resources": RESOURCES.get(level, []),
        "disclaimer": "Decision-support only. Predictions may be imperfect and must not be used for automated decisions."
    }
