# src/db.py

from sqlalchemy import create_engine, text
import pandas as pd

ENGINE = create_engine("sqlite:///data/gearbox_monitoring.db", echo=False)

def init_db():
    with open("sql/schema.sql") as f:
        sql = f.read()
    with ENGINE.connect() as conn:
        for stmt in sql.strip().split(";"):
            if stmt.strip():
                conn.execute(text(stmt))
        conn.commit()
    print("Database initialized.")

def log_reading(readings: dict) -> int:
    df = pd.DataFrame([readings])
    df.to_sql("sensor_readings", ENGINE, if_exists="append", index=False)
    with ENGINE.connect() as conn:
        result = conn.execute(text("SELECT MAX(id) FROM sensor_readings"))
        return result.scalar()

def log_prediction(reading_id: int, pred_result: dict):
    record = {
        "reading_id":   reading_id,
        "failure_prob": pred_result["failure_prob"],
        "prediction":   pred_result["prediction"],
        "alert_level":  pred_result["alert_level"],
    }
    pd.DataFrame([record]).to_sql("predictions", ENGINE, if_exists="append", index=False)

def get_prediction_history(n=50) -> pd.DataFrame:
    return pd.read_sql(
        f"SELECT * FROM predictions ORDER BY timestamp DESC LIMIT {n}",
        ENGINE
    )

if __name__ == "__main__":
    init_db()