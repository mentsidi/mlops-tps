import os
import time
import logging
import mlflow
from fastapi import FastAPI, Request
from fastapi.responses import Response
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from app.schemas import PredictionRequest, PredictionResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("ml-api")

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "BreastCancerClassifier")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")

mlflow.set_tracking_uri(MLFLOW_URI)
logger.info(f"Loading model {MODEL_NAME}@{MODEL_ALIAS} from {MLFLOW_URI}")

app = FastAPI(title="ML Inference API (monitored)", version="1.1.0")
model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")

REQUESTS = Counter(
    "api_requests_total",
    "Total API requests",
    ["method", "endpoint", "status"],
)
LATENCY = Histogram(
    "api_request_duration_seconds",
    "Request processing duration",
)


@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    duration = time.perf_counter() - start

    REQUESTS.labels(
        request.method, request.url.path, str(response.status_code)
    ).inc()
    LATENCY.observe(duration)

    logger.info(
        "method=%s path=%s status=%s latency=%.4f",
        request.method,
        request.url.path,
        response.status_code,
        duration,
    )
    return response


@app.get("/")
def home():
    return {"message": "ML API (monitored)", "model": MODEL_NAME}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    pred = int(model.predict([request.features])[0])
    logger.info(f"prediction={pred} label={'malignant' if pred == 1 else 'benign'}")
    return PredictionResponse(
        prediction=pred,
        label="malignant" if pred == 1 else "benign",
        probability=0.0,
    )