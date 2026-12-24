import os
import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

REF_PATH = "monitoring/reference_data.csv"
CUR_PATH = "monitoring/current_data.csv"
REPORT_PATH = "monitoring/drift_report.html"


def save_reference_data():
    df = pd.read_csv("data/processed/train.csv")
    df.to_csv(REF_PATH, index=False)
    print(f"Reference data saved: {REF_PATH} ({len(df)} rows)")


def detect_drift():
    reference = pd.read_csv(REF_PATH)
    current = pd.read_csv(CUR_PATH)

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current)
    report.save_html(REPORT_PATH)

    result = report.as_dict()
    drift_share = result["metrics"][0]["result"]["drift_share"]

    print(f"Drift share: {drift_share:.2%}")
    print(f"Report saved: {REPORT_PATH}")

    if drift_share > 0.5:
        print("DATA DRIFT DETECTED - retrain recommended")
    else:
        print("No significant drift")

    return drift_share


if __name__ == "__main__":
    if not os.path.exists(REF_PATH):
        save_reference_data()
    detect_drift()