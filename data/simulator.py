from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def generate_scada_data(n_samples: int = 10000) -> pd.DataFrame:
    np.random.seed(42)
    dates = [datetime.now() - timedelta(minutes=i) for i in range(n_samples)]

    data = pd.DataFrame(
        {
            "timestamp": dates,
            "vibration": np.random.normal(0.5, 0.2, n_samples),
            "bearing_temp": np.random.normal(65, 8, n_samples),
            "load": np.random.normal(75, 10, n_samples),
            "current": np.random.normal(120, 15, n_samples),
            "voltage": np.random.normal(415, 5, n_samples),
            "acoustic": np.random.normal(45, 8, n_samples),
        }
    )

    # Inject realistic failures (3% failure rate).
    failure_idx = np.random.choice(n_samples, int(n_samples * 0.03), replace=False)
    data.loc[failure_idx, "bearing_temp"] += np.random.normal(25, 5, len(failure_idx))
    data.loc[failure_idx, "vibration"] += np.random.normal(0.8, 0.2, len(failure_idx))
    data["failure_label"] = 0
    data.loc[failure_idx, "failure_label"] = 1

    data.to_csv("data/scada_data.csv", index=False)
    print(f"Simulated SCADA data generated: {n_samples} samples")
    return data


if __name__ == "__main__":
    generate_scada_data()
