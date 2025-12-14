import mlflow
import numpy as np
from fastapi import FastAPI
from src.api.pydantic_models import CustomerFeatures, PredictionResponse

app = FastAPI(title="Credit Risk Scoring API")

# Load best model from MLflow registry
MODEL_NAME = "Random_Forest"  # Replace with your best model name
MODEL_STAGE = "Production"

@app.on_event("startup")
def load_model():
    global model
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{MODEL_STAGE}")

@app.post("/predict", response_model=PredictionResponse)
def predict(data: CustomerFeatures):
    X = np.array(data.features).reshape(1, -1)
    risk_prob = model.predict_proba(X)[0][1]
    
    # Simple credit score conversion
    credit_score = int(850 - (risk_prob * 550))
    
    return PredictionResponse(
        risk_probability=round(risk_prob, 4),
        credit_score=credit_score
    )
