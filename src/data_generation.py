# src/data_generation.py

import numpy as np
import pandas as pd

def generate_gearbox_dataset(n_samples=5000, seed=42):
    """
    Generate realistic synthetic gearbox sensor data.
    Failure logic is based on real engineering thresholds.
    """
    np.random.seed(seed)

    # --- Normal operating ranges (healthy machine) ---
    temperature       = np.random.normal(loc=75, scale=10, size=n_samples)     # °C
    vibration         = np.random.normal(loc=0.5, scale=0.15, size=n_samples)  # mm/s RMS
    pressure          = np.random.normal(loc=4.5, scale=0.5, size=n_samples)   # bar
    stress            = np.random.normal(loc=120, scale=30, size=n_samples)    # MPa (from SolidWorks)
    rpm               = np.random.normal(loc=1450, scale=100, size=n_samples)  # RPM
    torque            = np.random.normal(loc=250, scale=40, size=n_samples)    # Nm
    load              = np.random.uniform(30, 90, size=n_samples)              # % of rated load
    operating_hours   = np.random.uniform(0, 10000, size=n_samples)            # hours
    lubrication_level = np.random.uniform(40, 100, size=n_samples)             # % (100 = full)

    # Clip to physically realistic bounds
    temperature       = np.clip(temperature, 30, 150)
    vibration         = np.clip(vibration, 0.05, 5.0)
    pressure          = np.clip(pressure, 1.0, 10.0)
    stress            = np.clip(stress, 20, 450)
    rpm               = np.clip(rpm, 500, 3000)

    # --- Failure logic (engineering-based rules) ---
    # A machine fails when multiple thresholds are simultaneously exceeded.
    # This mimics real industrial failure modes.
    failure_status = (
        (temperature > 100) |           # Overheating
        (vibration > 1.2) |             # Severe vibration
        (pressure < 2.5) |              # Oil starvation
        (stress > 300) |                # Yield stress approaching
        (lubrication_level < 20) |      # Critical lube loss
        (operating_hours > 8500)        # End of design life
    ).astype(int)

    # Add some random noise to failure labels (real data is messy)
    noise_mask = np.random.random(n_samples) < 0.03
    failure_status[noise_mask] = 1 - failure_status[noise_mask]

    df = pd.DataFrame({
        'temperature': np.round(temperature, 2),
        'vibration': np.round(vibration, 3),
        'pressure': np.round(pressure, 2),
        'stress': np.round(stress, 1),
        'rpm': np.round(rpm, 0),
        'torque': np.round(torque, 1),
        'load': np.round(load, 1),
        'operating_hours': np.round(operating_hours, 0),
        'lubrication_level': np.round(lubrication_level, 1),
        'failure_status': failure_status
    })

    return df

if __name__ == "__main__":
    df = generate_gearbox_dataset(n_samples=5000)
    df.to_csv("data/raw/gearbox_sensor_data.csv", index=False)
    print(f"Dataset saved. Shape: {df.shape}")
    print(f"Failure rate: {df['failure_status'].mean():.1%}")
    print(df.describe())