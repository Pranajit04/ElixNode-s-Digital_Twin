from pathlib import Path

import joblib
import numpy as np
import pandas as pd


class IndustrialAIAgent:
    def __init__(self, models_dir: str = "models") -> None:
        model_path = Path(models_dir)
        required_files = [
            model_path / "scaler.pkl",
            model_path / "anomaly_model.pkl",
            model_path / "fingerprint_model.pkl",
            model_path / "bearing_model.pkl",
        ]
        missing = [str(path) for path in required_files if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "Missing trained model files. Run `python generate_data_and_train.py` first. "
                f"Missing: {', '.join(missing)}"
            )

        self.scaler = joblib.load(model_path / "scaler.pkl")
        self.anomaly_model = joblib.load(model_path / "anomaly_model.pkl")
        self.fingerprint_model = joblib.load(model_path / "fingerprint_model.pkl")
        self.bearing_model = joblib.load(model_path / "bearing_model.pkl")
        self.scaled_features = ["vibration", "bearing_temp", "load", "current", "acoustic"]
        self.fingerprint_features = ["vibration", "bearing_temp", "load"]

    def process_data(self, sensor_data: dict) -> dict:
        df = pd.DataFrame([sensor_data])
        X_scaled = self.scaler.transform(df[self.scaled_features])

        is_anomaly = self.anomaly_model.predict(X_scaled)[0] == -1

        fp_indices = [self.scaled_features.index(name) for name in self.fingerprint_features]
        fp_input = X_scaled[:, fp_indices]
        recon = self.fingerprint_model.predict(fp_input)
        fingerprint_score = float(np.mean((fp_input - recon) ** 2))

        X_bearing = df[self.fingerprint_features].values
        bearing_risk = float(self.bearing_model.predict(X_bearing)[0])
        bearing_risk = max(0.0, min(1.0, bearing_risk))

        safety_score = 100 - (
            fingerprint_score * 35 + bearing_risk * 45 + (30 if is_anomaly else 0)
        )
        safety_score = max(0.0, min(100.0, safety_score))

        if safety_score < 55:
            recommendation = "CRITICAL: Reduce load immediately and schedule maintenance"
            action = "EMERGENCY ACTION REQUIRED"
        elif safety_score < 75:
            recommendation = "WARNING: Monitor bearing closely"
            action = "Watch closely"
        else:
            recommendation = "NORMAL OPERATION"
            action = "No action needed"

        return {
            "safety_score": round(safety_score, 1),
            "anomaly_detected": bool(is_anomaly),
            "fingerprint_deviation": round(fingerprint_score, 4),
            "bearing_risk": round(bearing_risk, 3),
            "recommendation": recommendation,
            "action": action,
        }
