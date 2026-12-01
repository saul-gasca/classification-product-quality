from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, FiniteFloat

project_root = Path(__file__).resolve().parents[1]
model_path = project_root / "artifacts" / "wine_quality_model.joblib"
bundle = joblib.load(model_path)

pipeline = bundle["pipeline"]
feature_columns = bundle["feature_columns"]
threshold = float(bundle["threshold"])
positive_class_index = list(pipeline.classes_).index(1)

app = FastAPI(title="Wine Quality Classification")


class WineFeatures(BaseModel):
    alcohol: FiniteFloat
    sulphates: FiniteFloat
    citric_acid: FiniteFloat
    fixed_acidity: FiniteFloat


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(wine: WineFeatures):
    row = pd.DataFrame(
        [{
            "alcohol": wine.alcohol,
            "sulphates": wine.sulphates,
            "citric acid": wine.citric_acid,
            "fixed acidity": wine.fixed_acidity,
        }],
        columns=feature_columns,
    )

    score = float(pipeline.predict_proba(row)[0, positive_class_index])

    return {
        "prediction": int(score >= threshold),
        "high_quality_score": score,
        "threshold": threshold,
    }