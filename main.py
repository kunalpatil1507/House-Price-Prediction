from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import pandas as pd
import joblib
import json

# Load model artifacts
model = joblib.load("models/gb_house_price_model.pkl")
scaler = joblib.load("models/scaler.pkl")

with open("columns.json", "r") as f:
    model_columns = json.load(f)

app = FastAPI(title="House Price Prediction API")

# ===================== INPUT SCHEMA =====================
class HouseInput(BaseModel):
    area: int
    bedrooms: int
    bathrooms: int
    stories: int
    mainroad: str
    guestroom: str
    basement: str
    hotwaterheating: str
    airconditioning: str
    parking: int
    prefarea: str
    furnishingstatus: str

# ===================== ROOT =====================
@app.get("/")
def root():
    return {"status": "House Price Prediction API is running"}

# ===================== PREDICTION =====================
@app.post("/predict")
def predict_price(data: HouseInput):
    input_dict = data.dict()

    # Convert to DataFrame
    df = pd.DataFrame([input_dict])

    # Match training encoding
    df = pd.get_dummies(df)

    # Add missing columns
    for col in model_columns:
        if col not in df.columns:
            df[col] = 0

    # Ensure correct order
    df = df[model_columns]

    # Scale
    df_scaled = scaler.transform(df)

    # Predict
    prediction = model.predict(df_scaled)[0]

    return {
        "predicted_price": round(float(prediction), 2)
    }
