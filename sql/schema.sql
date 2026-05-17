-- sql/schema.sql

CREATE TABLE IF NOT EXISTS sensor_readings (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       DATETIME DEFAULT CURRENT_TIMESTAMP,
    temperature     REAL,
    vibration       REAL,
    pressure        REAL,
    stress          REAL,
    rpm             REAL,
    torque          REAL,
    load            REAL,
    operating_hours REAL,
    lubrication_level REAL
);

CREATE TABLE IF NOT EXISTS predictions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    reading_id      INTEGER REFERENCES sensor_readings(id),
    timestamp       DATETIME DEFAULT CURRENT_TIMESTAMP,
    failure_prob    REAL,
    prediction      INTEGER,   -- 0=healthy, 1=failure
    alert_level     TEXT       -- HEALTHY / CAUTION / WARNING / CRITICAL
);

CREATE TABLE IF NOT EXISTS maintenance_alerts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id   INTEGER REFERENCES predictions(id),
    alert_time      DATETIME DEFAULT CURRENT_TIMESTAMP,
    alert_level     TEXT,
    action_taken    TEXT DEFAULT 'PENDING'
);