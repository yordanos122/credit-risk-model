from pydantic import BaseModel
from typing import List

class CustomerFeatures(BaseModel):
    features: List[float]  # expects list of numerical features

class PredictionResponse(BaseModel):
    risk_probability: float
    credit_score: int
