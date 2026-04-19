import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


class AIModels:
    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.anomaly_model = None
        self.fingerprint_model = None
        self.bearing_model = None

    def train_all(self, data_path: str = "data/scada_data.csv") -> None:
        data = pd.read_csv(data_path)
        features = ["vibration", "bearing_temp", "load", "current", "acoustic"]
        fingerprint_features = ["vibration", "bearing_temp", "load"]

        X = data[features]
        self.scaler.fit(X)
        joblib.dump(self.scaler, "models/scaler.pkl")

        X_scaled = self.scaler.transform(X)
        self.anomaly_model = IsolationForest(contamination=0.05, random_state=42)
        self.anomaly_model.fit(X_scaled)
        joblib.dump(self.anomaly_model, "models/anomaly_model.pkl")

        fp_indices = [features.index(name) for name in fingerprint_features]
        X_fp_scaled = X_scaled[:, fp_indices]

        self.fingerprint_model = MLPRegressor(
            hidden_layer_sizes=(16, 8, 16),
            activation="relu",
            solver="adam",
            max_iter=300,
            random_state=42,
        )
        self.fingerprint_model.fit(X_fp_scaled, X_fp_scaled)
        joblib.dump(self.fingerprint_model, "models/fingerprint_model.pkl")

        X_b = data[fingerprint_features].values
        y = data["failure_label"].values
        self.bearing_model = LinearRegression()
        self.bearing_model.fit(X_b, y)
        joblib.dump(self.bearing_model, "models/bearing_model.pkl")

        print("All AI models trained and saved successfully!")
