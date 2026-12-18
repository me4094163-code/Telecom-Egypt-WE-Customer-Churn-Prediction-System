from contextlib import asynccontextmanager
from typing import Literal
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = "models/churn_model.joblib"
model_store = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_store["pipeline"] = joblib.load(MODEL_PATH)
    yield
    model_store.clear()


app = FastAPI(
    title="Telecom Egypt (WE) Churn Prediction API",
    description="Predicts customer churn probability using the trained ML pipeline.",
    version="1.0.0",
    lifespan=lifespan,
)


class CustomerInput(BaseModel):
    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    tenure: int = Field(..., ge=0, le=120)
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(..., ge=0.0)
    TotalCharges: float = Field(..., ge=0.0)


class PredictionResponse(BaseModel):
    churn_prediction: int
    churn_label: str
    churn_probability: float
    risk_level: str


@app.get("/")
def health_check():
    return {"status": "ok", "service": "Telecom Egypt Churn Prediction API"}


@app.post("/predict", response_model=PredictionResponse)
def predict_churn(customer: CustomerInput):
    pipeline = model_store.get("pipeline")
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    input_df = pd.DataFrame([customer.model_dump()])
    prob = float(pipeline.predict_proba(input_df)[0][1])
    pred = int(prob >= 0.5)

    if prob >= 0.70:
        risk = "High"
    elif prob >= 0.40:
        risk = "Medium"
    else:
        risk = "Low"

    return PredictionResponse(
        churn_prediction=pred,
        churn_label="Yes" if pred == 1 else "No",
        churn_probability=round(prob, 4),
        risk_level=risk,
    )