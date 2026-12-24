import pandas as pd
import numpy as np

REF_PATH = "monitoring/reference_data.csv"
CUR_PATH = "monitoring/current_data.csv"


def simulate_drift(noise: float = 0.3):
    df = pd.read_csv(REF_PATH)
    for col in df.columns:
        if col != "target":
            df[col] = df[col] * (1 + np.random.normal(0, noise, size=len(df)))
    df.to_csv(CUR_PATH, index=False)
    print(f"Simulated drift saved: {CUR_PATH}")


if __name__ == "__main__":
    simulate_drift()