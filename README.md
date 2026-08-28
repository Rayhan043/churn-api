# Customer Churn Prediction API

End-to-end ML project that predicts telecom customer churn — from EDA to a deployed, containerized REST API.

## Pipeline
EDA → Preprocessing (ColumnTransformer) → Model Training (Logistic Regression, Random Forest + GridSearchCV) → FastAPI → Docker

## Tech Stack
Python, scikit-learn, FastAPI, Docker, pandas

## Run Locally
```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```
Visit `http://localhost:8000/docs` for the interactive API.

## Model
Random Forest (tuned via GridSearchCV), evaluated with Precision/Recall/F1 (imbalanced classification problem).

## API
`POST /predict` — accepts customer data, returns churn probability.
