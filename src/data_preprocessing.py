# src/preprocessing.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

def preprocess(input_path="data/raw/gearbox_sensor_data.csv",
               output_path="data/processed/"):

    df = pd.read_csv(input_path)
    print(f"Loaded: {df.shape}")

    # --- Step 1: Basic checks ---
    print("Missing values:\n", df.isnull().sum())
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)

    # --- Step 2: Feature engineering ---
    # These derived features carry physical meaning:

    # Heat index: high temp + high load = compounding risk
    df['heat_load_index'] = df['temperature'] * df['load'] / 100

    # Wear index: vibration x operating hours = cumulative damage proxy
    df['wear_index'] = df['vibration'] * df['operating_hours']

    # Stress ratio: how close to yield? (assuming yield = 400 MPa for steel)
    df['stress_ratio'] = df['stress'] / 400.0

    # Power proxy: torque × RPM (proportional to mechanical power)
    df['power_proxy'] = df['torque'] * df['rpm'] / 9550  # kW approximation

    # --- Step 3: Split features and target ---
    X = df.drop('failure_status', axis=1)
    y = df['failure_status']

    # --- Step 4: Train-test split (stratified to preserve failure ratio) ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # --- Step 5: Standardize (fit only on train, transform both) ---
    # StandardScaler: mean=0, std=1 — critical so high-RPM values don't
    # dominate distance-based models
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # Save scaler for use in the deployment app
    joblib.dump(scaler, "models/scaler.pkl")

    print(f"Train size: {X_train.shape}, Test size: {X_test.shape}")
    print(f"Failure rate (train): {y_train.mean():.1%}")

    return X_train_scaled, X_test_scaled, y_train, y_test, X.columns.tolist()

if __name__ == "__main__":
    preprocess()