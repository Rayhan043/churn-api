from fastapi import FastAPI
import joblib
import pandas as pd
from app.schema import CustomerData

app = FastAPI(title="Churn Prediction API")
model = joblib.load("app/model/churn_model.pkl")

@app.post("/predict")
def predict(data: CustomerData):
    df = pd.DataFrame([data.dict()])
    prob = model.predict_proba(df)[0][1]
    prediction = "Churn" if prob > 0.5 else "No Churn"
    return {"churn_probability": round(float(prob), 4), "prediction": prediction}