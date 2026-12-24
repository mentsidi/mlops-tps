import mlflow
from mlflow.tracking import MlflowClient

MODEL_NAME = "BreastCancerClassifier"
mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = MlflowClient()

versions = client.search_model_versions(f"name='{MODEL_NAME}'")
latest = max(versions, key=lambda v: int(v.version))

run = client.get_run(latest.run_id)
acc = run.data.metrics.get("accuracy", 0.0)
f1 = run.data.metrics.get("f1_score", 0.0)

print(f"Version: {latest.version}")
print(f"Accuracy: {acc:.4f} (min 0.90)")
print(f"F1: {f1:.4f} (min 0.90)")

if acc >= 0.90 and f1 >= 0.90:
    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias="candidate",
        version=latest.version,
    )
    print("Version set as 'candidate'")
else:
    print("Validation failed")