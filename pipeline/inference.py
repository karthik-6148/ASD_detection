
import joblib
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

scaler = joblib.load(MODEL_DIR / "scaler.pkl")
model = joblib.load(MODEL_DIR / "logistic_regression_asd.pkl")


def predict_asd(fc_features):
    # Convert features to 2D array
    X = np.asarray(fc_features, dtype=np.float32).reshape(1, -1)

    if X.shape[1] != 6670:
        raise ValueError(
            f"Expected 6670 features, received {X.shape[1]}"
        )

    # Apply the scaler fitted during training
    X_scaled = scaler.transform(X)

    # Predict: 1 = ASD, 0 = Control
    prediction = int(model.predict(X_scaled)[0])

    # Probabilities, if supported by the model
    probabilities = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X_scaled)[0]

    return prediction, probabilities
