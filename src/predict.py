# src/predict.py

import joblib
import numpy as np
import pandas as pd
from datetime import datetime

# Load model and scaler once at startup
model  = joblib.load("models/best_model.pkl")
scaler = joblib.load("models/scaler.pkl")

FEATURE_COLUMNS = [
    'temperature', 'vibration', 'pressure', 'stress',
    'rpm', 'torque', 'load', 'operating_hours', 'lubrication_level',
    'heat_load_index', 'wear_index', 'stress_ratio', 'power_proxy'
]

def engineer_features(raw_input: dict) -> np.ndarray:
    """Apply same feature engineering as preprocessing."""
    d = raw_input.copy()
    d['heat_load_index'] = d['temperature'] * d['load'] / 100
    d['wear_index']      = d['vibration'] * d['operating_hours']
    d['stress_ratio']    = d['stress'] / 400.0
    d['power_proxy']     = d['torque'] * d['rpm'] / 9550
    row = pd.DataFrame([d])[FEATURE_COLUMNS]
    return scaler.transform(row)

def predict_failure(raw_input: dict) -> dict:
    """
    Accept a dictionary of live sensor readings and return prediction.
    """
    X = engineer_features(raw_input)
    prob = model.predict_proba(X)[0][1]  # probability of failure
    pred = int(prob >= 0.5)

    # Maintenance recommendation logic
    if prob >= 0.75:
        status = "⚠️  CRITICAL — Immediate shutdown recommended"
        alert_level = "CRITICAL"
    elif prob >= 0.50:
        status = "🔶  WARNING — Schedule maintenance within 24h"
        alert_level = "WARNING"
    elif prob >= 0.25:
        status = "🔷  CAUTION — Monitor closely"
        alert_level = "CAUTION"
    else:
        status = "✅  HEALTHY — Normal operation"
        alert_level = "HEALTHY"

    result = {
        "timestamp":       datetime.now().isoformat(),
        "failure_prob":    round(float(prob), 4),
        "prediction":      pred,
        "alert_level":     alert_level,
        "status_message":  status,
        "input_readings":  raw_input,
    }
    return result

if __name__ == "__main__":
    # Example: simulate a deteriorating gearbox
    test_reading = {
        "temperature":       72,   # High — overheating
        "vibration":         0.4,   # High — likely bearing damage
        "pressure":          2.8,   # Low — oil pressure dropping
        "stress":            310,   # Near yield
        "rpm":               1400,
        "torque":            260,
        "load":              88,
        "operating_hours":   2200,  # Near end of design life
        "lubrication_level": 85,    # Critical
    }

    result = predict_failure(test_reading)
    print("\n=== PREDICTION RESULT ===")
    for k, v in result.items():
        print(f"  {k}: {v}")