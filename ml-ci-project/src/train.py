import os
import json
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score
from src.model import build_model, get_data_split


def main():
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    X_train, X_test, y_train, y_test = get_data_split()

    # حفظ البيانات كـ CSV (لاختبارات test_data و test_model)
    train_df = pd.DataFrame(X_train)
    train_df["target"] = y_train
    train_df.to_csv("data/processed/train.csv", index=False)

    test_df = pd.DataFrame(X_test)
    test_df["target"] = y_test
    test_df.to_csv("data/processed/test.csv", index=False)

    # تدريب الموديل
    model = build_model()
    model.fit(X_train, y_train)

    # حفظ الموديل
    joblib.dump(model, "models/model.joblib")

    # حساب الدقة وحفظها
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    with open("reports/metrics.json", "w") as f:
        json.dump({"accuracy": accuracy}, f, indent=2)

    print(f"✅ Training done. Accuracy = {accuracy:.4f}")


if __name__ == "__main__":
    main()