import os
import mlflow
from fastapi import FastAPI
from app.schemas import PredictionRequest, PredictionResponse

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "BreastCancerClassifier")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")

mlflow.set_tracking_uri(MLFLOW_URI)

app = FastAPI(title="ML Inference API", version="1.0.0")

model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")


@app.get("/")
def home():
    return {"message": "ML API is running", "model": MODEL_NAME}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    pred = int(model.predict([request.features])[0])
    return PredictionResponse(
        prediction=pred,
        label="malignant" if pred == 1 else "benign",
        probability=0.0,
    )