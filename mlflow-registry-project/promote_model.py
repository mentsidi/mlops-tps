import mlflow
from mlflow.tracking import MlflowClient

MODEL_NAME = "BreastCancerClassifier"
mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = MlflowClient()

candidate = client.get_model_version_by_alias(MODEL_NAME, "candidate")
run = client.get_run(candidate.run_id)

if run.data.metrics.get("accuracy", 0) >= 0.90:
    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias="champion",
        version=candidate.version,
    )
    print(f"Version {candidate.version} promoted to 'champion'")
else:
    print("Cannot promote")