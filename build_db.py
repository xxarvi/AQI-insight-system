"""Person 1: load city_day.csv into SQLite.  Run: python build_db.py"""
import sqlite3
import sys

import pandas as pd

CSV, DB = "city_day.csv", "aqi.db"

# (name, lowest AQI, highest AQI, health advice) - India's CPCB scale
CATEGORIES = [
    ("Good", 0, 50, "Air is clean. Enjoy outdoor activities."),
    ("Satisfactory", 51, 100, "Very sensitive people may feel minor breathing discomfort."),
    ("Moderate", 101, 200, "People with asthma, lung or heart disease should limit long outdoor exertion."),
    ("Poor", 201, 300, "Reduce outdoor exercise. Sensitive people should stay indoors where possible."),
    ("Very Poor", 301, 400, "Avoid outdoor exercise. Wear a well-fitted N95 mask outside."),
    ("Severe", 401, 10000, "Stay indoors and keep windows closed. Seek medical help if breathing is difficult."),
]

SCHEMA = """
DROP VIEW IF EXISTS features;
DROP TABLE IF EXISTS predictions;
DROP TABLE IF EXISTS readings;
DROP TABLE IF EXISTS cities;
DROP TABLE IF EXISTS aqi_categories;

CREATE TABLE cities (city_id INTEGER PRIMARY KEY, city TEXT UNIQUE NOT NULL);
CREATE TABLE readings (
    city_id INTEGER NOT NULL REFERENCES cities(city_id),
    date TEXT NOT NULL,
    pm25 REAL, pm10 REAL, no2 REAL, aqi REAL,
    PRIMARY KEY (city_id, date)
);
CREATE TABLE aqi_categories (name TEXT PRIMARY KEY, low INTEGER, high INTEGER, advice TEXT);

-- One row per city per day: today's values, recent history and tomorrow's AQI.
-- Joins use real calendar dates, so gaps in the data are not mistaken for 'yesterday'.
CREATE VIEW features AS
WITH r AS (
    SELECT *, AVG(aqi) OVER (
        PARTITION BY city_id ORDER BY CAST(julianday(date) AS INTEGER)
        RANGE BETWEEN 6 PRECEDING AND CURRENT ROW) AS aqi_avg7
    FROM readings
)
SELECT c.city, r.date, r.pm25, r.pm10, r.no2, r.aqi,
       y.aqi AS aqi_yesterday, d.aqi AS aqi_2days_ago, r.aqi_avg7,
       CAST(strftime('%m', r.date) AS INTEGER) AS month,
       t.aqi AS aqi_tomorrow, t.date AS target_date
FROM r
JOIN cities c ON c.city_id = r.city_id
LEFT JOIN readings y ON y.city_id = r.city_id AND y.date = date(r.date, '-1 day')
LEFT JOIN readings d ON d.city_id = r.city_id AND d.date = date(r.date, '-2 day')
LEFT JOIN readings t ON t.city_id = r.city_id AND t.date = date(r.date, '+1 day');
"""


def main():
    try:
        df = pd.read_csv(CSV)
    except FileNotFoundError:
        sys.exit(f"Put {CSV} (from Kaggle) in this folder, then run again.")

    df = df.rename(columns={"City": "city", "Date": "date", "PM2.5": "pm25",
                            "PM10": "pm10", "NO2": "no2", "AQI": "aqi"})
    df = df[["city", "date", "pm25", "pm10", "no2", "aqi"]].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["pm25", "pm10", "no2", "aqi"], how="all")
    df = df.drop_duplicates(subset=["city", "date"])

    con = sqlite3.connect(DB)
    con.executescript(SCHEMA)
    cities = sorted(df["city"].unique())
    con.executemany("INSERT INTO cities (city) VALUES (?)", [(c,) for c in cities])
    ids = dict(con.execute("SELECT city, city_id FROM cities"))
    df["city_id"] = df["city"].map(ids)
    df.drop(columns="city").to_sql("readings", con, if_exists="append", index=False)
    con.executemany("INSERT INTO aqi_categories VALUES (?,?,?,?)", CATEGORIES)
    con.commit()
    con.close()
    print(f"Created {DB}: {len(cities)} cities, {len(df)} daily readings.")


if __name__ == "__main__":
    main()
